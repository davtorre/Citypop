CC      = gcc
# _POSIX_C_SOURCE=200809L (POSIX.1-2008) restores clock_gettime/CLOCK_MONOTONIC/strdup
# declarations that strict -std=c99 hides on glibc (Debian build, PMD-001 §1) — without it,
# strdup has no visible prototype and the compiler assumes an `int` return, silently truncating
# its actual `char *` on 64-bit systems. Additive only: -std=c99 stays the language standard.
CFLAGS  = -std=c99 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -pedantic -g -O2
LDFLAGS =

# ---- skinny-headers ----
SKINNY     = deps/ursula/deps/skinny-headers
SKINNY_INC = -I$(SKINNY)/skinny-csv -I$(SKINNY)/skinny-log -I$(SKINNY)/skinny-reader

# ---- HiGHS ----
HIGHS_INC    = $(shell pkg-config --cflags highs)
HIGHS_LIB    = $(shell pkg-config --libs highs)
# Bake in the runtime search path so libhighs.so.1/libhighs.dylib is found without exporting
# LD_LIBRARY_PATH by hand (micromamba activate doesn't set it for linked binaries — PMD-001 §1).
HIGHS_PREFIX = $(shell pkg-config --variable=prefix highs)
HIGHS_RPATH  = -Wl,-rpath,$(HIGHS_PREFIX)/lib

PLATFORM_LIBS = -lm

URSULA_INC = -Ideps/ursula

.PHONY: all clean

all:

clean:
	rm -f *.o prototypes/*.o

## ---- Prototype targets ----

prototype_validate: prototypes/validate_data.c
	$(CC) $(CFLAGS) prototypes/validate_data.c \
		$(URSULA_INC) $(SKINNY_INC) \
		-o prototypes/validate_data

prototype_solver: prototypes/solver.c
	$(CC) $(CFLAGS) prototypes/solver.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(HIGHS_RPATH) $(PLATFORM_LIBS) \
		-o prototypes/solver

prototype_siesta: prototypes/prototype_siesta.c
	$(CC) $(CFLAGS) prototypes/prototype_siesta.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(HIGHS_RPATH) $(PLATFORM_LIBS) \
		-o prototypes/prototype_siesta

prototype_dynamo: prototypes/prototype_dynamo.c
	$(CC) $(CFLAGS) prototypes/prototype_dynamo.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(HIGHS_RPATH) $(PLATFORM_LIBS) \
		-o prototypes/prototype_dynamo

# Exploratory spike (not brief-driven, see file header) -- centroid-clustering
# / HiGHS warm-start hypothesis test, benchmarked against a cold rebuild
# baseline on a random sample of real Siesta census tracts.
prototype_siesta_v2: prototypes/prototype_siesta_v2.c
	$(CC) $(CFLAGS) prototypes/prototype_siesta_v2.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(HIGHS_RPATH) $(PLATFORM_LIBS) \
		-o prototypes/prototype_siesta_v2

# Same spike, DYNAMO/SCB schema (N_AGENTS=8/N_DWELLINGS=10, much smaller
# per-macroregion column count than Siesta) -- see file header.
prototype_dynamo_v2: prototypes/prototype_dynamo_v2.c
	$(CC) $(CFLAGS) prototypes/prototype_dynamo_v2.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(HIGHS_RPATH) $(PLATFORM_LIBS) \
		-o prototypes/prototype_dynamo_v2

## ---- Targets below, added by project-manager briefs ----
