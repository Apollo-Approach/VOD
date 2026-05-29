FROM python:3.13-slim

RUN apt-get update && apt-get install -y \
    potrace \
    openssh-client \
    build-essential \
    git \
    autotools-dev \
    autopoint \
    libtool \
    intltool \
    pkg-config \
    libpng-dev \
    libglib2.0-dev \
    swig \
    && git clone https://github.com/autotrace/autotrace.git /tmp/autotrace \
    && cd /tmp/autotrace \
    && ./autogen.sh \
    && ./configure --prefix=/usr --without-magick --without-pstoedit \
    && make \
    && make install \
    && ldconfig \
    && rm -rf /tmp/autotrace /var/lib/apt/lists/*

WORKDIR /app

# We'll copy the SSH key into the container or mount it at runtime
# so the container can SSH into Llamabox passwordless.
# Note: In production, secrets shouldn't be baked into the image.

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api_server.py .

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]
