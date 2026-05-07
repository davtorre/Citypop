CC      = gcc
CFLAGS  = -std=c99 -Wall -Wextra -pedantic -g -O2
LDFLAGS =

# ---- skinny-headers ----
SKINNY     = deps/skinny-headers
SKINNY_INC = -I$(SKINNY)/skinny-csv -I$(SKINNY)/skinny-log -I$(SKINNY)/skinny-reader

# ---- GLPK ----
GLPK_INC = -I/opt/homebrew/include
GLPK_LIB = -L/opt/homebrew/lib -lglpk

PLATFORM_LIBS = -lm

.PHONY: all clean

all:

clean:
	rm -f *.o

## ---- Targets below, added by project-manager briefs ----
