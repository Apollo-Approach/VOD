# **Orchestrating GPU VRAM Handoffs: System Architecture, Latency Dynamics, and Mitigation of Out-of-Memory Edge Cases**

## **Introduction**

The orchestration of highly dynamic, compute-intensive workloads on shared NVIDIA infrastructure represents one of the most complex challenges in modern systems engineering. In environments where hardware resources are heavily constrained, a single physical GPU must often be multiplexed between disparate applications. A prevalent architectural pattern involves maintaining a persistent, highly optimized inference server—such as llama.cpp operating in router mode—to handle streaming large language model (LLM) requests, while occasionally preempting this service to dynamically spawn specialized PyTorch scripts for batched inference, fine-tuning, or multimodal processing.  
This operational paradigm introduces profound friction at the intersection of the Linux kernel, the proprietary NVIDIA driver stack, and the memory allocators of the respective user-space applications. When physical Video Random Access Memory (VRAM) is fiercely contested, the orchestration of handoffs requires far more than basic process termination. The interaction between systemd process management, memory locking mechanisms (--mlock), and the NVIDIA driver's asynchronous teardown routines creates a perilous landscape filled with race conditions, memory fragmentation, and kernel-level deadlocks.  
This comprehensive research report provides an exhaustive analysis of the system architecture governing CUDA Virtual Memory Management (VMM) during process handoffs on Ubuntu Linux. It directly addresses the physiological teardown delays inherent to CUDA contexts following a SIGTERM signal, dissects the precise edge cases that trigger PyTorch torch.OutOfMemoryError exceptions in the millisecond window post-termination, and details the phenomenon of "zombie" contexts holding kernel-level file descriptors. Finally, the analysis presents robust, production-ready scripting patterns utilizing both bash and Python (pynvml) to guarantee zero-collision VRAM handoffs, ensuring uninterrupted uptime for shared GPU infrastructure.

## **1\. The Architecture of VRAM Allocation and Context Switching**

To fully conceptualize the friction points that occur during a VRAM handoff between llama.cpp and PyTorch, one must first dissect the hierarchy of GPU memory ownership. On an Ubuntu Linux host running the proprietary NVIDIA driver stack, GPU memory is not managed in the same monolithic, transparent manner as system RAM under the Linux kernel's standard Memory Management Unit (MMU). Instead, the NVIDIA kernel module stack (comprising nvidia.ko, nvidia-uvm.ko, and associated modeset drivers) maintains its own independent page tables, manages the hardware MMU located directly on the GPU die, and strictly enforces memory boundaries through context registries.

### **1.1 The CUDA Context Lifecycle**

When a process—whether a statically compiled C++ llama.cpp inference server or a dynamically interpreted PyTorch Python script—first invokes a runtime CUDA API call (such as loading a model's weights into memory or simply evaluating torch.cuda.is\_available()), the underlying driver creates a localized environment known as a "CUDA Context." This context is analogous to a standard CPU process thread but exists almost entirely within the GPU's isolated execution environment.  
The CUDA context serves as the primary container for all GPU-side state. It holds the vital state required to execute compute kernels, including the page table mappings that link virtual memory addresses to physical VRAM blocks, the hardware execution queues (commonly referred to as CUDA streams), synchronization primitives (such as events and asynchronous barriers), and the allocated memory segments themselves.1  
While a single multi-threaded process can theoretically maintain multiple contexts across different devices, a typical machine learning workload maintains a single primary context per physical GPU.4 Crucially, the VRAM allocated to this specific context is inextricably bound to the lifespan of the context itself. In the Linux environment, this lifespan is intrinsically tied to the file descriptors (FDs) open in the host operating system against the /dev/nvidiaX character device nodes.5 As long as the host process maintains an open handle to the device node, the NVIDIA driver preserves the context and, by extension, locks the associated VRAM.

### **1.2 The Illusion of Immediate Deallocation**

In standard CPU-bound software engineering, terminating a process via a standard OS signal (SIGTERM) or a forced kill (SIGKILL) causes the Linux kernel to almost instantaneously reclaim the physical memory pages. The operating system simply marks the pages as free in its internal allocation tables, requiring negligible clock cycles.  
In the CUDA ecosystem, memory reclamation is significantly more complex, highly stateful, and strictly asynchronous. Because the GPU operates asynchronously from the CPU to maximize throughput and avoid blocking the host thread, memory allocations and deallocations are frequently queued in a stream rather than executed immediately.2 When a process exits, the operating system must notify the NVIDIA kernel driver to initiate a teardown of the context.8  
The driver cannot simply mark the memory as free. It must first halt any kernels currently executing on the Streaming Multiprocessors (SMs), safely flush hardware buffers and L2 cache lines to prevent cross-process data leakage, and systematically reset the GPU page tables before the VRAM is physically available for a subsequent process.3 This intricate sequence of hardware-level cleanup creates a distinct, non-zero latency gap between the moment the CPU process dies and the moment the GPU driver considers the VRAM available for reallocation.

### **1.3 Asynchronous Execution and Stream-Ordered Allocations**

The delay in VRAM reclamation is further exacerbated by the introduction of stream-ordered memory allocators in modern CUDA architectures (CUDA 11.2 and later). APIs such as cudaMallocAsync and cudaFreeAsync enable applications to order memory allocation and deallocation dynamically with other work launched into a CUDA stream, avoiding the heavy synchronization overhead of traditional cudaMalloc.2  
While stream-ordered allocation dramatically improves the internal performance of an application like PyTorch, it complicates the teardown phase. When a process terminates abruptly, the driver must unwind these asynchronous streams, ensuring that pending memory operations are safely discarded without leaving the GPU memory controller in an inconsistent state.2 The driver maintains memory pools, and the disintegration of the host process means these pools must be meticulously deconstructed.10 If a process crashes and leaves the context in a corrupted state (e.g., throwing a cudaErrorContextIsDestroyed error), the driver must fall back to a heavier, more time-consuming cleanup routine to sanitize the device.8

## **2\. Llama.cpp, Systemd, and the \--mlock Paradigm**

To serve Local Large Language Models (LLMs) effectively in production environments, llama.cpp (specifically the llama-server binary) is frequently deployed as a continuous, persistent background service managed by systemd.12 Recent iterations of llama-server include robust router modes capable of managing multiple models simultaneously and handling concurrent requests efficiently.15  
However, despite these advancements in routing and concurrency, the software explicitly lacks a bulk /models/unload-all API endpoint.15 While individual models can theoretically be unloaded via the API, resetting the entire state of the GPU to a pristine condition programmatically through the application layer is unreliable. Consequently, stopping the entire server process via standard OS signaling (systemctl stop) remains the default, most deterministic pattern for forcibly clearing VRAM prior to launching localized, highly sensitive PyTorch scripts.15

### **2.1 The Mechanics and Overhead of \--mlock**

The orchestration scenario specifies that the llama.cpp service is running with the \--mlock flag. The mlock() (memory lock) POSIX system call is a critical performance tuning parameter. It instructs the Linux kernel to lock a specified range of the process's virtual address space strictly into physical system RAM, explicitly preventing those pages from ever being paged out to disk (swap space) by the kernel's memory management daemons.16  
In the context of llama.cpp, which frequently utilizes memory-mapped files (mmap) to load quantized GGUF model weights into system RAM before transferring them to the GPU, \--mlock ensures that the model weights remain instantly accessible.16 Without \--mlock, if the system experiences memory pressure, the Linux kernel might swap out portions of the model to disk. When the inference engine subsequently attempts to read those weights, it incurs massive page-fault latency, causing token generation speeds to plummet.17 While \--mlock is highly effective at preventing these severe inference latency spikes 19, it introduces profound overhead during the service teardown sequence.  
When a process utilizing extensively locked memory is terminated, the OS memory manager cannot simply discard the page references. It must systematically unpin these pages, decrementing reference counts across the kernel's memory tracking structures before they can be returned to the free list. On machines hosting massive models (e.g., 70B parameter models requiring 40GB+ of RAM), unpinning tens of gigabytes of locked memory requires non-trivial CPU cycles. This CPU-bound operation occurs synchronously during process termination, delaying the kernel's ability to close the file descriptors associated with the GPU, thereby delaying the onset of the CUDA context teardown.

### **2.2 Systemd Configuration: LimitMEMLOCK and KillMode**

To utilize \--mlock successfully, the operating system must permit the process to lock unlimited amounts of memory. By default, Linux imposes strict ulimits on memory locking to prevent a single user-space process from freezing the entire system by exhausting physical RAM. Therefore, the systemd service file managing llama.cpp must explicitly include the directive LimitMEMLOCK=infinity.20 This circumvents the default OS limits, but it deeply entwines the process with the physical state of the hardware, ensuring that teardown will be a heavy operation.  
Furthermore, the exact behavior of the termination sequence is governed by the KillMode directive within the systemd unit configuration.24

| systemd KillMode | Behavior on systemctl stop | Implications for GPU Workloads |
| :---- | :---- | :---- |
| control-group (Default) | Sends SIGTERM to all processes in the cgroup. | Safest default. Ensures child processes spawned by the main application are also signaled. |
| process | Sends SIGTERM only to the main process. | **Dangerous for GPUs.** Child processes may be orphaned, creating zombie contexts that lock VRAM indefinitely.24 |
| mixed | Sends SIGTERM to main process, SIGKILL to children. | Can cause abrupt context corruption in child processes, forcing the NVIDIA driver into slow recovery paths.24 |
| none | No processes are killed by systemd. | Requires a custom ExecStop script. High risk of failure if the custom script does not meticulously track all PIDs.24 |

By default, systemd utilizes KillMode=control-group. This instructs systemd to send a SIGTERM (Signal 15\) to all processes within the service's control group. If the processes do not exit within the defined TimeoutStopSec parameter (which defaults to 90 seconds in many distributions), systemd escalates to a SIGKILL (Signal 9). A SIGKILL cannot be caught, blocked, or ignored by the application; the kernel violently terminates the process.  
When llama.cpp receives the initial SIGTERM, its internal shutdown handlers execute.25 However, depending on the precise state of the inference engine—whether it is in the middle of a massive matrix multiplication kernel on the GPU or actively transferring large KV cache tensors over the PCIe bus—the internal threads may take a substantial amount of time to reach a safe synchronization point and cleanly abort.26 Therefore, invoking systemctl stop llama.service is not an instantaneous annihilation of the process; it is a request for graceful termination that the highly parallelized process attempts to honor, contributing significantly to the overall teardown delay.

## **3\. The Teardown Delay: Does systemctl stop Guarantee Immediate VRAM Release?**

To directly address the primary inquiry of this research: **No, executing systemctl stop llama.service does not guarantee the immediate and total release of CUDA VRAM.** There is an absolute, measurable, and highly variable teardown delay that occurs across multiple layers of the system stack.  
This delay is the sum of three distinct chronological phases: User-Space Cleanup, Kernel-Level Resource Reclamation, and NVML Polling Latency.

### **3.1 Phase 1: User-Space Cleanup Latency**

The timeline begins the exact millisecond the systemctl stop command is issued. The OS delivers the SIGTERM signal. As established, llama.cpp intercepts this signal. If the server is actively processing a batch of tokens, the CUDA streams must reach a synchronization boundary. Memory mapped files must be flushed or closed, and the \--mlock pinned memory must be prepared for release.  
If the server is hanging due to an RPC issue or a heavy tensor upload 26, it may ignore the SIGTERM entirely, forcing the administrator (or systemd's timeout mechanism) to eventually issue a SIGKILL. If a SIGKILL is issued, Phase 1 is bypassed entirely. While this seems faster, abruptly severing the connection shifts the entire burden of cleanup to the kernel and the driver, which can actually increase driver-side latency as it must reconcile an unexpectedly severed connection without the application having called cudaDeviceReset() or cudaFree().27

### **3.2 Phase 2: Kernel-Level Resource Reclamation**

Once the CPU process exits (gracefully or forcefully), the Linux kernel initiates task teardown. It decrements memory references and systematically closes all open file descriptors held by the process, including the critical handles to the /dev/nvidia0 device nodes.  
The closure of these specific FDs triggers an internal release callback within the NVIDIA kernel module. At this precise moment, the NVIDIA driver must perform a low-level context teardown.8 As documented in NVIDIA's architectural references, once a host process disintegrates, the CUDA runtime context "will disappear in some unspecified fashion" maintained by the driver.10  
The driver's teardown routine must accomplish several blocking tasks:

1. **Halt Hardware Execution:** It must preempt any running kernels on the SMs belonging to that context.  
2. **Flush Caches:** It must clear L2 cache lines associated with the process to ensure data security and maintain coherency.3  
3. **Unmap Memory:** It must iterate through the GPU's page tables and systematically unmap the VRAM allocations, returning the physical blocks to the driver's global memory pool.

On enterprise-grade GPUs (e.g., 24GB RTX 3090/4090s, or 80GB A100s) where massive blocks of contiguous memory were allocated for 35B+ parameter model weights and extensive KV caches, this internal bookkeeping is non-trivial. Depending on the complexity of the allocations, the current utilization of the PCIe bus, and the speed of the host CPU communicating with the driver, this driver-level cleanup can take anywhere from 50 to over 500 milliseconds.29

### **3.3 Phase 3: NVML Polling and Reporting Latency**

The final layer of delay—and the one most deceptive to orchestration scripts—is observability. External monitoring tools and Python verification scripts universally rely on the NVIDIA Management Library (NVML) to query VRAM status.32 Common CLI tools like nvidia-smi are essentially just lightweight wrappers around this C-based NVML API.34  
Crucially, NVML does not provide real-time, microsecond-accurate memory statistics via hardware interrupts. Instead, it relies on periodic internal polling of the driver's state registry. Even if an orchestration script aggressively queries NVML in a tight loop without a sleep delay, the underlying driver state surfaced to NVML may not immediately reflect the newly freed memory.35  
Consequently, an NVML query might report that VRAM is still fully occupied for a brief temporal window *after* the driver has already logically freed it at the hardware level. Conversely, and more dangerously, if the driver is bogged down in a complex teardown, NVML might lag in updating the allocation status, creating a race condition where a script reads stale state.

### **Synthesis of the Teardown Timeline**

The cumulative effect of these three phases means that the exact millisecond systemctl stop llama.service successfully returns control to the bash prompt, the VRAM is almost certainly still locked in the teardown phase. The CPU process is dead, but the GPU memory is functionally unusable. Launching a subsequent workload during this "Danger Zone" will unequivocally result in an immediate allocation failure.

## **4\. PyTorch Context Initialization and the OOM Edge Case**

The second facet of the orchestration inquiry asks if there are known edge cases where PyTorch might throw an Out of Memory (OOM) error if it tries to allocate memory the exact millisecond after llama.cpp receives a SIGTERM.  
This is not merely an edge case; if orchestrated without a deliberate, verified delay loop, a race condition leading to a PyTorch torch.OutOfMemoryError is the **expected, deterministic, and standard behavior**.37

### **4.1 The Mechanics of the Race Condition**

When a dynamic PyTorch script is launched, one of the first operations it performs—often implicitly triggered the moment a developer calls .to("cuda") on a model or tensor—is the initialization of the PyTorch CUDA caching allocator.  
To maximize runtime performance, PyTorch does not allocate memory on the GPU block-by-block using raw, native cudaMalloc calls.2 Raw cudaMalloc operations are synchronizing events that stall the GPU, drastically reducing throughput.2 Instead, PyTorch attempts to aggressively reserve massive pools of VRAM upfront directly from the driver, which it then sub-allocates internally using its own high-speed memory management algorithms.  
If a script attempts to initialize this PyTorch caching allocator in the exact millisecond following the llama.cpp SIGTERM, the following sequence occurs:

1. The llama.cpp context is still collapsing; the VRAM is physically and logically occupied by the driver's teardown routine.  
2. PyTorch queries the available VRAM via the CUDA runtime API.  
3. The API returns the currently free VRAM (which is near zero, as the teardown is incomplete).  
4. PyTorch determines that the available VRAM is insufficient to instantiate its default caching pool or load the first layer of its model weights.  
5. PyTorch immediately throws a fatal exception: torch.OutOfMemoryError: CUDA out of memory. Tried to allocate X GiB... and the Python process crashes entirely.37

### **4.2 The Threat of VRAM Fragmentation**

Even if the orchestration script is delayed slightly and PyTorch manages to launch just as the memory is being freed, a secondary, highly insidious edge case exists: **Memory Fragmentation**.  
During the lifecycle of a complex process like llama.cpp, memory is allocated and freed in various chunks as requests stream in and out. When llama.cpp tears down, the driver frees these chunks. If PyTorch begins allocating memory *while* the teardown is ongoing, it might find that the total free memory reported by the driver is theoretically sufficient, but no single *contiguous* block of memory is large enough to hold a specific tensor (e.g., a massive attention weight matrix or a single layer's large KV cache).37  
By default, the PyTorch CUDA memory allocator strictly requires contiguous physical memory blocks for standard tensor allocations.37 If the GPU address space is fragmented into non-contiguous pieces by the simultaneous teardown of a previous context, the allocation will fail. This results in a deeply frustrating OOM error where the logs state that sufficient memory exists, but the allocation still failed due to fragmentation.37

### **4.3 Mitigation Strategy: PYTORCH\_ALLOC\_CONF**

To definitively mitigate the fragmentation edge case during rapid process handoffs, modern PyTorch distributions introduce a critical environment variable parameter: PYTORCH\_ALLOC\_CONF=expandable\_segments:True.37  
When this configuration is set in the environment prior to launching the script, PyTorch is instructed to bypass the strict hardware requirement for physically contiguous VRAM pages. Instead, it utilizes underlying CUDA virtual memory APIs to dynamically map non-contiguous physical pages into a contiguous virtual address space.37  
This architectural shift completely eliminates fragmentation as a failure mode during rapid handoffs. Even if the previous context's memory is freeing irregularly, leaving a checkerboard of available VRAM, as long as the absolute sum of free memory accommodates the requirement, PyTorch will successfully map the tensor without throwing an OOM.37 It is considered a mandatory best practice to inject export PYTORCH\_ALLOC\_CONF="expandable\_segments:True" into the execution environment of any dynamically spawned PyTorch script sharing a heavily utilized GPU.

## **5\. Zombie Processes and Invisible Memory Leaks**

Before attempting to implement a verification script to manage these handoffs, systems engineers must account for a systemic anomaly in Linux GPU management: "Zombie" processes and invisible VRAM occupation.  
Frequently, after a CUDA process is forcefully terminated—such as a complex, multi-threaded Python data loader crashing, or a failing inference server timing out—the parent process exits and completely disappears from standard CPU monitoring tools like htop, top, or ps.28 However, child threads or memory handles may become orphaned in a "zombie" state, or worse, stuck waiting on hardware locks (D-state, uninterruptible sleep) deep within the kernel.

### **5.1 The nvidia-smi Blind Spot**

In these zombie scenarios, querying nvidia-smi or utilizing NVML APIs yields highly deceptive results. The NVML tools might accurately report that 14 GB of VRAM is currently "Used" in the global memory summary, yet the detailed internal process list at the bottom of the nvidia-smi output shows absolutely no active processes.7  
This severe monitoring blind spot occurs because nvidia-smi relies on active context registration to map memory to a PID. If the context is corrupted, partially destroyed, or if a subprocess is clinging to the hardware device without a fully initialized runtime context, NVML will fail to map the utilized memory back to a specific Process ID.45 To the observer relying solely on nvidia-smi, the GPU appears to have permanently leaked memory to an invisible entity.

### **5.2 Exposing the Truth with Kernel Tools: fuser and lsof**

To achieve robust orchestration, scripts cannot rely solely on the memory capacity metrics provided by NVML. They must interact directly with the Linux kernel's Virtual File System (VFS) to verify that absolutely no process holds an open File Descriptor (FD) against the GPU device nodes.  
On Linux architectures, NVIDIA GPUs are mapped to character devices in the /dev directory (e.g., /dev/nvidia0 for the first GPU, alongside /dev/nvidiactl and /dev/nvidia-modeset for control operations).5 When any process accesses the GPU, the Linux kernel mandates that it hold an open file handle to these specific device nodes.  
The standard Linux fuser utility (e.g., fuser \-v /dev/nvidia\*) and the lsof utility (lsof /dev/nvidia\*) bypass NVML entirely. They query the kernel's /proc filesystem directly to compile an exhaustive list of all PIDs currently holding open handles to these hardware devices.5  
If systemctl stop llama.service has been issued, but fuser \-v /dev/nvidia0 still returns a PID, the GPU is definitively **not** free, regardless of what nvidia-smi's free memory metric might falsely suggest.42 Any robust verification script must poll the device nodes for complete abandonment before proceeding, and if necessary, use the extracted PIDs to issue a targeted kill \-9 to purge the zombies.5

### **5.3 The Nuclear Option: \--gpu-reset**

In severe operational incidents where a zombie process cannot be killed even via kill \-9 because it is deadlocked in kernel space, the hardware itself requires a reset. The command nvidia-smi \--gpu-reset \-i 0 forces a driver-level teardown of all state.34  
However, this command is fraught with peril. It will instantly fail if any process (even critical system components like Xorg, or an orphaned Python script) is still recognized by the OS as attached to the device.52 Furthermore, NVIDIA has officially marked GPU reset functionality as deprecated in recent driver branches (version 570 and above), meaning it can no longer be relied upon as a programmatic fallback in automated orchestration workflows.54 Consequently, relying heavily on fuser to track and kill processes *before* they deadlock is the only viable path forward.

## **6\. Orchestration Best Practices for Shared GPUs**

Based on the architectural constraints detailed in the preceding sections, orchestrating the handoff from a persistent llama.cpp service to dynamic PyTorch scripts requires a highly defensive, multi-layered approach.

### **Table 1: Diagnostic Tools for VRAM and Process Verification**

| Tool | Core Mechanism | Primary Use Case in Orchestration | Limitations |
| :---- | :---- | :---- | :---- |
| **nvidia-smi** | Queries NVML API | General overview, total memory tracking.34 | Suffers from polling lag; blind to zombie processes without contexts.7 |
| **pynvml** | Python bindings for NVML | Programmatic polling of memory stats.32 | Same limitations as nvidia-smi; cannot easily force-kill processes.55 |
| **fuser** | Queries Kernel VFS (/proc) | Identifying PIDs holding open /dev/nvidia handles.5 | Cannot report the amount of VRAM a process is using, only that it is attached.45 |
| **lsof** | Queries Kernel VFS | Alternative to fuser for tracking open files.6 | Can be slower than fuser in deeply nested process trees. |

### **6.1 Concurrency and the Need for Mutexes**

A primary hazard in automated orchestration is concurrent launch attempts. If an automated CI/CD pipeline, a web server backend, or a distributed task queue (like Celery) receives multiple inference requests simultaneously, the system may attempt to trigger the systemctl stop and spawn multiple PyTorch scripts at the exact same time.  
To prevent catastrophic collision, the operating system's flock (file locking) mechanism must be utilized to create a strict system-wide mutex.56 A lockfile ensures that only one instance of the orchestration script can manage the handoff sequence at any given time. Any concurrent requests are forced to wait in a queue or exit gracefully, ensuring that the VRAM check logic is never executed by two scripts simultaneously.

## **7\. Robust Verification Scripting Patterns**

To guarantee that VRAM is pristine before launching a PyTorch subprocess, the orchestration script must enforce a strict, ordered state machine. It must explicitly wait for the llama.cpp process to vanish, verify the kernel file descriptors are closed using fuser, aggressively terminate any discovered zombies, and finally assert that the NVML memory metrics cross the necessary free threshold.  
Below are exhaustive, production-ready implementations in both Bash and Python.

### **7.1 The Bash Implementation (Shell/Subprocess Orchestration)**

Bash is highly effective for this specific task because it natively integrates with standard Linux CLI utilities (systemctl, fuser, nvidia-smi, flock) without requiring external dependencies.  
The following script pattern employs flock for concurrency control, issues the termination signal, implements the critical dual-verification polling loop, and exports the anti-fragmentation variables.

Bash  
\#\!/bin/bash  
\# gpu\_handoff.sh  
\# Critical Execution Requirement:   
\# Must be executed via flock to prevent race conditions:  
\# flock /tmp/gpu\_handoff.lock./gpu\_handoff.sh

GPU\_ID=0  
DEVICE\_NODE="/dev/nvidia${GPU\_ID}"  
\# Define the minimum free memory required by the PyTorch workload in MiB  
REQUIRED\_FREE\_MIB=14000   
TIMEOUT\_SEC=30

echo "\[INFO\] Initiating strictly verified GPU handoff on $DEVICE\_NODE..."

\# 1\. Gracefully stop the llama.cpp service (Sends SIGTERM)  
sudo systemctl stop llama.service

\# 2\. VERIFICATION PHASE A: Poll Kernel File Descriptors (Zombie Check)  
\# We must ensure the OS has fully reclaimed the device handles before checking memory.  
elapsed=0  
echo "\[INFO\] Polling kernel file descriptors via fuser..."  
while sudo fuser \-v "$DEVICE\_NODE" \>/dev/null 2\>&1; do  
    if; then  
        echo " Timeout waiting for processes to release $DEVICE\_NODE."  
        echo " Attempting forceful kernel-level cleanup (SIGKILL)..."  
          
        \# Extract raw PIDs holding the device and force kill them  
        PIDS=$(sudo fuser \-v "$DEVICE\_NODE" 2\>/dev/null | awk '{for(i=1;i\<=NF;i++) if($i\~/\[0-9\]+/) print $i}')  
        for pid in $PIDS; do  
            echo " Killing stubborn PID: $pid"  
            sudo kill \-9 "$pid" 2\>/dev/null  
        done  
        sleep 2 \# Give the driver a moment to process the abrupt SIGKILL  
        break  
    fi  
    sleep 0.5  
    elapsed=$(echo "$elapsed \+ 0.5" | bc)  
done

\# 3\. VERIFICATION PHASE B: Poll NVML for Hardware Memory State  
\# Now that no process owns the device, we wait for the driver to finish flushing caches.  
elapsed=0  
echo "\[INFO\] Polling NVML for physical memory state..."  
while true; do  
    \# Extract just the raw integer value of free memory in MiB for numeric comparison  
    FREE\_MEM=$(nvidia-smi \--query-gpu=memory.free \--format=csv,noheader,nounits \-i $GPU\_ID)  
      
    if; then  
        echo " VRAM verified clear. Free memory: ${FREE\_MEM} MiB."  
        break  
    fi

    if; then  
        echo " Timeout. VRAM remains occupied ($FREE\_MEM MiB free). Potential unrecoverable kernel leak."  
        exit 1  
    fi  
      
    sleep 0.5  
    elapsed=$(echo "$elapsed \+ 0.5" | bc)  
done

\# 4\. EXECUTION PHASE: Launch PyTorch with fragmentation mitigation  
echo "\[INFO\] Bootstrapping PyTorch environment..."  
\# CRITICAL: Mitigate VRAM fragmentation edge cases during handoff  
export PYTORCH\_ALLOC\_CONF="expandable\_segments:True"  
export CUDA\_VISIBLE\_DEVICES=$GPU\_ID

\# Exec replaces the bash process with the python process, passing signals directly to python  
exec python3 run\_inference.py

#### **Architectural Breakdown of the Bash Pattern:**

* **Concurrency (flock):** By wrapping the script execution in flock, the OS guarantees that if a second inference request arrives, it will simply block and wait until the first run\_inference.py script finishes and releases the lock.56  
* **Sequential Dual-Verification:** The script dictates that fuser MUST clear before nvidia-smi is even checked. This explicitly prevents nvidia-smi's polling lag from returning a false positive while the process is technically still dying in user-space.  
* **Automated Zombie Purge:** If fuser fails to clear within the timeout, the awk command isolates the offending PIDs and issues an automatic kill \-9.5 This self-healing mechanism is crucial for continuous uptime.  
* **Process Replacement (exec):** Using exec at the end ensures that the Bash shell does not remain in memory waiting for Python to finish; the Python process inherits the PID of the script.

### **7.2 The Python Implementation (pynvml and subprocess)**

For microservices environments where orchestration is handled by a primary Python supervisor daemon (e.g., a FastAPI server managing task queues), relying on external shell scripts can be brittle and difficult to monitor. Using the pynvml library allows direct programmatic access to the NVIDIA Management Library's C-bindings.32  
*Note: While pynvml provides exceptional resolution for querying memory, it cannot query OS-level FDs. Therefore, the Python script must use the subprocess module to wrap fuser for the zombie check, combining the precision of the NVML API with the ground truth of the Linux VFS.*

Python  
import os  
import time  
import subprocess  
import pynvml  
import logging

logging.basicConfig(level=logging.INFO, format\='%(asctime)s \[%(levelname)s\] %(message)s')

def stop\_llama\_service():  
    """Issues SIGTERM to the systemd service managing llama.cpp."""  
    logging.info("Signaling llama.service to stop...")  
    subprocess.run(\["sudo", "systemctl", "stop", "llama.service"\], check=True)

def wait\_for\_fd\_release(gpu\_id: int, timeout: int \= 30) \-\> bool:  
    """Polls the OS Virtual File System to ensure no processes hold the device node."""  
    device\_node \= f"/dev/nvidia{gpu\_id}"  
    start\_time \= time.time()  
      
    logging.info(f"Polling OS VFS to verify release of {device\_node}...")  
    while time.time() \- start\_time \< timeout:  
        \# fuser returns 0 if processes are found, 1 if empty  
        result \= subprocess.run(\["sudo", "fuser", "-v", device\_node\],   
                                stdout=subprocess.DEVNULL,   
                                stderr=subprocess.DEVNULL)  
        if result.returncode\!= 0:  
            logging.info("Kernel file descriptors successfully released.")  
            return True \# No processes holding the FD  
        time.sleep(0.5)  
          
    logging.warning("Timeout waiting for FDs. Attempting force kill of zombie processes...")  
      
    \# Fallback: Extract PIDs and force kill  
    try:  
        fuser\_out \= subprocess.check\_output(\["sudo", "fuser", "-v", device\_node\], text=True, stderr=subprocess.STDOUT)  
        pids \= \[word for word in fuser\_out.split() if word.isdigit()\]  
        for pid in pids:  
            logging.warning(f"Issuing SIGKILL to zombie PID: {pid}")  
            subprocess.run(\["sudo", "kill", "-9", pid\])  
        time.sleep(2) \# Allow kernel time to process SIGKILL  
        return True  
    except subprocess.CalledProcessError:  
        logging.error("Failed to execute fuser fallback kill.")  
        return False

def wait\_for\_vram(gpu\_id: int, required\_free\_mb: int, timeout: int \= 30) \-\> bool:  
    """Uses pynvml to directly poll the driver for required free VRAM."""  
    pynvml.nvmlInit()  
    try:  
        handle \= pynvml.nvmlDeviceGetHandleByIndex(gpu\_id)  
        start\_time \= time.time()  
          
        logging.info("Polling NVML for hardware memory state...")  
        while time.time() \- start\_time \< timeout:  
            mem\_info \= pynvml.nvmlDeviceGetMemoryInfo(handle)  
            \# Convert raw bytes to MiB for logical comparison  
            free\_mb \= mem\_info.free / (1024 \*\* 2)  
              
            if free\_mb \>= required\_free\_mb:  
                logging.info(f"VRAM verified clear. Available capacity: {free\_mb:.2f} MiB")  
                return True  
              
            \# Programmatic polling can be much faster than spawning nvidia-smi binaries  
            time.sleep(0.2)   
              
        logging.error(f"Timeout. VRAM blocked. Only {free\_mb:.2f} MiB free.")  
        return False  
    finally:  
        \# Crucial: Always shutdown NVML to prevent handle leaks  
        pynvml.nvmlShutdown()

def launch\_pytorch\_inference(gpu\_id: int):  
    """Launches the PyTorch payload with highly optimized environment variables."""  
    logging.info("Bootstrapping PyTorch payload...")  
    env \= os.environ.copy()  
      
    \# Restrict PyTorch's visibility to only the target GPU  
    env \= str(gpu\_id)  
      
    \# CRITICAL: Enable expandable segments to mitigate VRAM fragmentation   
    \# occurring from the immediate context handoff.  
    env \= "expandable\_segments:True"  
      
    \# Launch subprocess. In a real environment, capture output as needed.  
    subprocess.run(\["python3", "run\_inference.py"\], env=env)

def orchestrate\_handoff():  
    TARGET\_GPU \= 0  
    REQUIRED\_MIB \= 14000 \# Configurable based on model requirements  
      
    stop\_llama\_service()  
      
    if not wait\_for\_fd\_release(TARGET\_GPU):  
        raise RuntimeError("Failed to clear GPU file descriptors. OS hooks remain.")  
          
    if not wait\_for\_vram(TARGET\_GPU, REQUIRED\_MIB):  
        raise RuntimeError("Failed to reclaim sufficient physical VRAM from driver.")  
          
    launch\_pytorch\_inference(TARGET\_GPU)

if \_\_name\_\_ \== "\_\_main\_\_":  
    \# Note: In a production setting, this entry point MUST be wrapped in a file lock   
    \# (e.g., using the 'filelock' python package) to prevent concurrent execution.  
    orchestrate\_handoff()

#### **Architectural Advantages of the Python Pattern:**

* **Programmatic Granularity:** The pynvml library queries the underlying C-API directly.32 Calling nvmlDeviceGetMemoryInfo entirely avoids the heavy system overhead of spawning new bash subprocesses to execute and string-parse the nvidia-smi binary in a tight loop.59 This allows for much faster, higher-resolution polling.  
* **Exception Handling and Telemetry:** Python allows for rich logging modules and structured exception handling. If the handoff fails, the script can throw a structured exception that is easily caught by the supervisor daemon, integrating cleanly into application telemetry systems (e.g., Prometheus, Datadog).  
* **Precise Calculations:** Converting raw byte counts directly from the NVML structs to megabytes (1024 2\) ensures exact threshold matching, avoiding the parsing errors common when dealing with nvidia-smi's text output.59

## **8\. Conclusion**

Orchestrating GPU handoffs between a long-running, memory-locked llama.cpp service and dynamically executed PyTorch scripts is a deeply complex operation. It sits at the intersection of operating system memory management, kernel-level signaling, and the asynchronous behaviors of proprietary hardware drivers.  
The analysis confirms unequivocally that systemctl stop merely initiates a teardown sequence; it is strictly asynchronous. The CUDA context destruction latency—aggravated by the unpinning of \--mlock memory pages—creates a hazardous temporal gap where physical VRAM remains occupied even after the CPU process has terminated. Attempting to allocate memory during this gap is the primary driver of PyTorch OutOfMemoryError exceptions.  
To achieve absolute reliability, infrastructure architectures must abandon naive sequential execution. Mitigation requires a comprehensive strategy: configuring PyTorch to survive fragmented address spaces using expandable\_segments:True, utilizing OS-level file locks to prevent concurrent race conditions, and implementing highly defensive polling scripts. By forcing the orchestrator to verify both the release of kernel-level file descriptors via the Linux Virtual File System (fuser) and the replenishment of the driver's memory pool via nvidia-smi or pynvml, systems engineers can achieve zero-collision VRAM handoffs. Implementing these strict state-machine verifications guarantees uninterrupted uptime and maximizes the return on investment for shared, high-value GPU infrastructure.

#### **Works cited**

1. 4.11. Asynchronous Data Copies — CUDA Programming Guide \- NVIDIA Documentation, accessed May 22, 2026, [https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/async-copies.html)  
2. 4.3. Stream-Ordered Memory Allocator — CUDA Programming Guide, accessed May 22, 2026, [https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)  
3. 2.3. Asynchronous Execution — CUDA Programming Guide, accessed May 22, 2026, [https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)  
4. question about how cuda context works · Issue \#1430 · NVIDIA/TensorRT \- GitHub, accessed May 22, 2026, [https://github.com/NVIDIA/TensorRT/issues/1430](https://github.com/NVIDIA/TensorRT/issues/1430)  
5. kill processes shown by sudo fuser filtered by COMMAND column, accessed May 22, 2026, [https://unix.stackexchange.com/questions/602204/kill-processes-shown-by-sudo-fuser-filtered-by-command-column](https://unix.stackexchange.com/questions/602204/kill-processes-shown-by-sudo-fuser-filtered-by-command-column)  
6. Can I stop all processes using CUDA in Linux without rebooting? \[closed\] \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/4354257/can-i-stop-all-processes-using-cuda-in-linux-without-rebooting](https://stackoverflow.com/questions/4354257/can-i-stop-all-processes-using-cuda-in-linux-without-rebooting)  
7. 11 GB of GPU RAM used, and no process listed by nvidia-smi, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/11-gb-of-gpu-ram-used-and-no-process-listed-by-nvidia-smi/44459](https://forums.developer.nvidia.com/t/11-gb-of-gpu-ram-used-and-no-process-listed-by-nvidia-smi/44459)  
8. Fix cudaErrorContextIsDestroyed: CUDA Context Lifecycle Issues | RightNow AI, accessed May 22, 2026, [https://www.rightnowai.co/guides/cuda-errors/cuda-error-context-destroyed](https://www.rightnowai.co/guides/cuda-errors/cuda-error-context-destroyed)  
9. When to use cudaThreadExit() \- CUDA Programming and Performance, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/when-to-use-cudathreadexit/15124](https://forums.developer.nvidia.com/t/when-to-use-cudathreadexit/15124)  
10. Control cuda runtime context destruction \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/control-cuda-runtime-context-destruction/49343](https://forums.developer.nvidia.com/t/control-cuda-runtime-context-destruction/49343)  
11. How do I mitigate CUDA's very long initialization delay? \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/42298010/how-do-i-mitigate-cudas-very-long-initialization-delay](https://stackoverflow.com/questions/42298010/how-do-i-mitigate-cudas-very-long-initialization-delay)  
12. Misc. bug: Unable to start llama-server as systemd service without specifying huggingface cache options · Issue \#20952 · ggml-org/llama.cpp \- GitHub, accessed May 22, 2026, [https://github.com/ggml-org/llama.cpp/issues/20952](https://github.com/ggml-org/llama.cpp/issues/20952)  
13. Running llama-server as a persistent systemd service on Linux (Debian/Ubuntu) \- Reddit, accessed May 22, 2026, [https://www.reddit.com/r/LocalLLaMA/comments/1riic5m/running\_llamaserver\_as\_a\_persistent\_systemd/](https://www.reddit.com/r/LocalLLaMA/comments/1riic5m/running_llamaserver_as_a_persistent_systemd/)  
14. Engineer's Guide to Local LLMs with LLaMA.cpp on Linux \- DEV Community, accessed May 22, 2026, [https://dev.to/avatsaev/pro-developers-guide-to-local-llms-with-llamacpp-qwen-coder-qwencode-on-linux-15h](https://dev.to/avatsaev/pro-developers-guide-to-local-llms-with-llamacpp-qwen-coder-qwencode-on-linux-15h)  
15. Your GPU Is Full. llama.cpp Has No “Unload All” Button. Here's the Fix. | by Rost Glukhov, accessed May 22, 2026, [https://medium.com/practical-llm-systems/your-gpu-is-full-llama-cpp-has-no-unload-all-button-heres-the-fix-4c1951d391c1](https://medium.com/practical-llm-systems/your-gpu-is-full-llama-cpp-has-no-unload-all-button-heres-the-fix-4c1951d391c1)  
16. Why MMAP in llama.cpp hides true memory usage \- Hacker News, accessed May 22, 2026, [https://news.ycombinator.com/item?id=35426679](https://news.ycombinator.com/item?id=35426679)  
17. 30B model now needs only 5.8GB of RAM? How? · ggml-org llama.cpp · Discussion \#638, accessed May 22, 2026, [https://github.com/ggml-org/llama.cpp/discussions/638](https://github.com/ggml-org/llama.cpp/discussions/638)  
18. Understanding memory usage \#1876 \- ggml-org llama.cpp \- GitHub, accessed May 22, 2026, [https://github.com/ggml-org/llama.cpp/discussions/1876](https://github.com/ggml-org/llama.cpp/discussions/1876)  
19. Tune llama.cpp on Apple Silicon: 7 Flags | Medium, accessed May 22, 2026, [https://medium.com/@michael.hannecke/tuning-llama-cpp-on-apple-silicon-843f37a6c3dc](https://medium.com/@michael.hannecke/tuning-llama-cpp-on-apple-silicon-843f37a6c3dc)  
20. LLMs on Linux with FastFlowLM \- Lemonade Server, accessed May 22, 2026, [https://lemonade-server.ai/flm\_npu\_linux.html](https://lemonade-server.ai/flm_npu_linux.html)  
21. Linux FLM beta issue · Issue \#1296 · lemonade-sdk/lemonade \- GitHub, accessed May 22, 2026, [https://github.com/lemonade-sdk/lemonade/issues/1296](https://github.com/lemonade-sdk/lemonade/issues/1296)  
22. Deploy the newest Qwen3.5 and Gemma4 models of ANY sizes RIGHT NOW on Rockchip NPU using the latest version of rk-llama.cpp\! \- Reddit, accessed May 22, 2026, [https://www.reddit.com/r/RockchipNPU/comments/1sc8fir/deploy\_the\_newest\_qwen35\_and\_gemma4\_models\_of\_any/](https://www.reddit.com/r/RockchipNPU/comments/1sc8fir/deploy_the_newest_qwen35_and_gemma4_models_of_any/)  
23. Jetson AGX Orin (64GB) : Qwen3.6-35B-A3B 양자화 (Q5\_K\_M) \- 파란크리스마스 \- 티스토리, accessed May 22, 2026, [https://bluexmas.tistory.com/1410](https://bluexmas.tistory.com/1410)  
24. systemd.kill \- Freedesktop.org, accessed May 22, 2026, [https://www.freedesktop.org/software/systemd/man/systemd.kill.html](https://www.freedesktop.org/software/systemd/man/systemd.kill.html)  
25. Add timeout to stop the server automatically when idling for too long. by Sumandora · Pull Request \#10742 · ggml-org/llama.cpp \- GitHub, accessed May 22, 2026, [https://github.com/ggerganov/llama.cpp/pull/10742](https://github.com/ggerganov/llama.cpp/pull/10742)  
26. Weekly GitHub Report for Llama.cpp: February 16, 2026 \- Buttondown, accessed May 22, 2026, [https://buttondown.com/weekly-project-news/archive/weekly-github-report-for-llamacpp-february-16-5777/](https://buttondown.com/weekly-project-news/archive/weekly-github-report-for-llamacpp-february-16-5777/)  
27. linux \- CUDA context destruction at host process termination \- Stack ..., accessed May 22, 2026, [https://stackoverflow.com/questions/19184865/cuda-context-destruction-at-host-process-termination](https://stackoverflow.com/questions/19184865/cuda-context-destruction-at-host-process-termination)  
28. PyTorch doesn't free GPU's memory of it gets aborted due to out-of-memory error, accessed May 22, 2026, [https://discuss.pytorch.org/t/pytorch-doesnt-free-gpus-memory-of-it-gets-aborted-due-to-out-of-memory-error/13775](https://discuss.pytorch.org/t/pytorch-doesnt-free-gpus-memory-of-it-gets-aborted-due-to-out-of-memory-error/13775)  
29. Delay before kernel runs? \- CUDA \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/delay-before-kernel-runs/304251](https://forums.developer.nvidia.com/t/delay-before-kernel-runs/304251)  
30. CUDA Device properties \- CUDA Runtime API :: CUDA Toolkit Documentation, accessed May 22, 2026, [https://docs.nvidia.com/cuda/cuda-runtime-api/group\_\_CUDART\_\_DEVICE.html](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html)  
31. CUDA 8.0 \- cudaMemcpy() \- linear or constant time operation? \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/45567472/cuda-8-0-cudamemcpy-linear-or-constant-time-operation](https://stackoverflow.com/questions/45567472/cuda-8-0-cudamemcpy-linear-or-constant-time-operation)  
32. NVIDIA Management Library (NVML), accessed May 22, 2026, [https://developer.nvidia.com/management-library-nvml](https://developer.nvidia.com/management-library-nvml)  
33. Identify and monitor NVIDIA GPU usage in Kaggle notebooks | by Sangeeth Keeriyadath, accessed May 22, 2026, [https://medium.com/@sangeek/identify-and-monitor-nvidia-gpu-usage-in-kaggle-notebooks-aa485e5e26e2](https://medium.com/@sangeek/identify-and-monitor-nvidia-gpu-usage-in-kaggle-notebooks-aa485e5e26e2)  
34. nvidia-smi Docs, accessed May 22, 2026, [https://docs.nvidia.com/deploy/nvidia-smi/](https://docs.nvidia.com/deploy/nvidia-smi/)  
35. Monitor GPU Utilization in Real Time: A Complete Guide \- DigitalOcean, accessed May 22, 2026, [https://www.digitalocean.com/community/tutorials/monitoring-gpu-utilization-in-real-time](https://www.digitalocean.com/community/tutorials/monitoring-gpu-utilization-in-real-time)  
36. GPU usage monitoring (CUDA) \- Unix & Linux Stack Exchange, accessed May 22, 2026, [https://unix.stackexchange.com/questions/38560/gpu-usage-monitoring-cuda](https://unix.stackexchange.com/questions/38560/gpu-usage-monitoring-cuda)  
37. Troubleshooting GPU Memory Out-of-Memory Errors \- NVIDIA Documentation, accessed May 22, 2026, [https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/memory.html](https://docs.nvidia.com/nim/large-language-models/latest/troubleshooting/memory.html)  
38. Pytorch appears to be crashing due to OOM prematurely?, accessed May 22, 2026, [https://discuss.pytorch.org/t/pytorch-appears-to-be-crashing-due-to-oom-prematurely/131039](https://discuss.pytorch.org/t/pytorch-appears-to-be-crashing-due-to-oom-prematurely/131039)  
39. CUDA OOM Error when plenty of free memory is available · Issue \#12804 · Comfy-Org/ComfyUI \- GitHub, accessed May 22, 2026, [https://github.com/Comfy-Org/ComfyUI/issues/12804](https://github.com/Comfy-Org/ComfyUI/issues/12804)  
40. CUDA OOM during Inference : r/pytorch \- Reddit, accessed May 22, 2026, [https://www.reddit.com/r/pytorch/comments/vwj4eh/cuda\_oom\_during\_inference/](https://www.reddit.com/r/pytorch/comments/vwj4eh/cuda_oom_during_inference/)  
41. Optimizing Token Generation in PyTorch Decoder Models | Towards Data Science, accessed May 22, 2026, [https://towardsdatascience.com/optimizing-token-generation-in-pytorch-decoder-models/](https://towardsdatascience.com/optimizing-token-generation-in-pytorch-decoder-models/)  
42. Working with GPU | fastai, accessed May 22, 2026, [https://fastai1.fast.ai/dev/gpu.html](https://fastai1.fast.ai/dev/gpu.html)  
43. Memory on GPU not freed after the program is killed. \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/memory-on-gpu-not-freed-after-the-program-is-killed/62311](https://forums.developer.nvidia.com/t/memory-on-gpu-not-freed-after-the-program-is-killed/62311)  
44. NVIDIA dGPU shows active but nvidia-smi says "No devices found" on Linux Mint 21.3 with PRIME on-demand \- Reddit, accessed May 22, 2026, [https://www.reddit.com/r/linuxmint/comments/1nm5t8a/nvidia\_dgpu\_shows\_active\_but\_nvidiasmi\_says\_no/](https://www.reddit.com/r/linuxmint/comments/1nm5t8a/nvidia_dgpu_shows_active_but_nvidiasmi_says_no/)  
45. Provide solution for "GPU MEM used by PID but no GPU LOAD" \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/provide-solution-for-gpu-mem-used-by-pid-but-no-gpu-load/237753](https://forums.developer.nvidia.com/t/provide-solution-for-gpu-mem-used-by-pid-but-no-gpu-load/237753)  
46. How to kill unknown process that eating up the GPU memory? \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/how-to-kill-unknown-process-that-eating-up-the-gpu-memory/237756](https://forums.developer.nvidia.com/t/how-to-kill-unknown-process-that-eating-up-the-gpu-memory/237756)  
47. How to kill process on GPUs with PID in nvidia-smi using keyword? \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/50193538/how-to-kill-process-on-gpus-with-pid-in-nvidia-smi-using-keyword](https://stackoverflow.com/questions/50193538/how-to-kill-process-on-gpus-with-pid-in-nvidia-smi-using-keyword)  
48. fuser \-v /dev/nvidia\* and lsof not responding \- Unix & Linux Stack Exchange, accessed May 22, 2026, [https://unix.stackexchange.com/questions/772224/fuser-v-dev-nvidia-and-lsof-not-responding](https://unix.stackexchange.com/questions/772224/fuser-v-dev-nvidia-and-lsof-not-responding)  
49. How to kill all processes using a given GPU? \- Unix & Linux Stack Exchange, accessed May 22, 2026, [https://unix.stackexchange.com/questions/250244/how-to-kill-all-processes-using-a-given-gpu](https://unix.stackexchange.com/questions/250244/how-to-kill-all-processes-using-a-given-gpu)  
50. How to clear GPU memory occupied by zombie process if it's parent is init? \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/40470565/how-to-clear-gpu-memory-occupied-by-zombie-process-if-its-parent-is-init](https://stackoverflow.com/questions/40470565/how-to-clear-gpu-memory-occupied-by-zombie-process-if-its-parent-is-init)  
51. How to reset GPUs?--GPU Compute Service-Byteplus, accessed May 22, 2026, [https://docs.byteplus.com/en/docs/gpu/Resetting-GPUs](https://docs.byteplus.com/en/docs/gpu/Resetting-GPUs)  
52. GPU Memory not freeing itself \- PyTorch Forums, accessed May 22, 2026, [https://discuss.pytorch.org/t/gpu-memory-not-freeing-itself/4671](https://discuss.pytorch.org/t/gpu-memory-not-freeing-itself/4671)  
53. Reset dedicated GPU after it gets stuck \- Linux \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/reset-dedicated-gpu-after-it-gets-stuck/208589](https://forums.developer.nvidia.com/t/reset-dedicated-gpu-after-it-gets-stuck/208589)  
54. GPU reset deprecated (570+) \- Drivers \- NVIDIA Developer Forums, accessed May 22, 2026, [https://forums.developer.nvidia.com/t/gpu-reset-deprecated-570/331532](https://forums.developer.nvidia.com/t/gpu-reset-deprecated-570/331532)  
55. How to measure GPU usage per process in Windows using python? \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/51702335/how-to-measure-gpu-usage-per-process-in-windows-using-python](https://stackoverflow.com/questions/51702335/how-to-measure-gpu-usage-per-process-in-windows-using-python)  
56. Bash script that waits until GPU is free \- Super User, accessed May 22, 2026, [https://superuser.com/questions/1864569/bash-script-that-waits-until-gpu-is-free](https://superuser.com/questions/1864569/bash-script-that-waits-until-gpu-is-free)  
57. Welcome to py3nvml's documentation\!, accessed May 22, 2026, [https://py3nvml.readthedocs.io/en/latest/](https://py3nvml.readthedocs.io/en/latest/)  
58. gpuopenanalytics/pynvml: Provide Python access to the NVML library for GPU diagnostics \- GitHub, accessed May 22, 2026, [https://github.com/gpuopenanalytics/pynvml](https://github.com/gpuopenanalytics/pynvml)  
59. How to check if GPU memory is available using PyOpenCL \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/29810613/how-to-check-if-gpu-memory-is-available-using-pyopencl](https://stackoverflow.com/questions/29810613/how-to-check-if-gpu-memory-is-available-using-pyopencl)  
60. How to get every second's GPU usage in Python \- Stack Overflow, accessed May 22, 2026, [https://stackoverflow.com/questions/67707828/how-to-get-every-seconds-gpu-usage-in-python](https://stackoverflow.com/questions/67707828/how-to-get-every-seconds-gpu-usage-in-python)
