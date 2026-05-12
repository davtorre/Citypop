CC      = gcc
CFLAGS  = -std=c99 -Wall -Wextra -pedantic -g -O2
LDFLAGS =

# ---- skinny-headers ----
SKINNY     = deps/ursula/deps/skinny-headers
SKINNY_INC = -I$(SKINNY)/skinny-csv -I$(SKINNY)/skinny-log -I$(SKINNY)/skinny-reader

# ---- GLPK ----
GLPK_INC = -I/opt/homebrew/include
GLPK_LIB = -L/opt/homebrew/lib -lglpk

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

## ---- Targets below, added by project-manager briefs ----
