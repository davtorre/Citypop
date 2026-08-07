CC      = gcc
CFLAGS  = -std=c99 -Wall -Wextra -pedantic -g -O2
LDFLAGS =

# ---- skinny-headers ----
SKINNY     = deps/ursula/deps/skinny-headers
SKINNY_INC = -I$(SKINNY)/skinny-csv -I$(SKINNY)/skinny-log -I$(SKINNY)/skinny-reader

# ---- HiGHS ----
HIGHS_INC = $(shell pkg-config --cflags highs)
HIGHS_LIB = $(shell pkg-config --libs highs)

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
		$(HIGHS_LIB) $(PLATFORM_LIBS) \
		-o prototypes/solver

prototype_siesta: prototypes/prototype_siesta.c
	$(CC) $(CFLAGS) prototypes/prototype_siesta.c \
		$(URSULA_INC) $(SKINNY_INC) $(HIGHS_INC) \
		$(HIGHS_LIB) $(PLATFORM_LIBS) \
		-o prototypes/prototype_siesta

## ---- Targets below, added by project-manager briefs ----
