#!/bin/bash
sudo systemctl list-units --type=service > /tmp/services.txt
grep -i "api" /tmp/services.txt
grep -i "vod" /tmp/services.txt
grep -i "uvicorn" /tmp/services.txt
