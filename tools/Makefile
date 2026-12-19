CC ?= gcc
CFLAGS ?= -O3 -Wall -Wextra -Werror -std=c11
LDFLAGS ?=
LDLIBS ?= -lcrypto
OUT ?= omarchy-snap

all: $(OUT)

$(OUT): omarchy-snap.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $< $(LDLIBS)

clean:
	rm -f $(OUT)

.PHONY: all clean
