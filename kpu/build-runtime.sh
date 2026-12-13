#!/bin/sh
# Run on K230 Ubuntu, in a directory containing runtime.c and the two nncase files.
set -eu
: "${NNCASE_SO:?set NNCASE_SO to the absolute path of the K230 nncaseruntime extension}"
gcc -std=gnu11 -march=rv64gcv -O3 -fno-math-errno -I. -shared -fPIC runtime.c gnne.c \
    -Wl,-Bsymbolic,--no-as-needed -lpython3.12 "$NNCASE_SO" -lm -o native.so
chmod 755 native.so
