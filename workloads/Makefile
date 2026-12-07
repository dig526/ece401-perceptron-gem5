# Cross-compile static RV64 binaries for gem5 SE mode, or native for checking.
#   make riscv     (needs riscv64-linux-gnu-gcc)
#   make native    (host binaries; used to produce expected checksums)
PROGS = corr xor qsort textscan
RVCC ?= riscv64-linux-gnu-gcc
CFLAGS ?= -O2 -static -fno-pie -no-pie

riscv: $(addprefix bin/riscv/,$(PROGS))
native: $(addprefix bin/native/,$(PROGS))

bin/riscv/%: %.c common.h
	@mkdir -p bin/riscv
	$(RVCC) $(CFLAGS) -o $@ $<
bin/native/%: %.c common.h
	@mkdir -p bin/native
	$(CC) -O2 -o $@ $<

expected: native
	@for p in $(PROGS); do ./bin/native/$$p; done | tee expected_native.txt
clean:
	rm -rf bin
