# -ffp-contract=off is required: Python/numpy never fuse a*b+c into an FMA, and
# letting the compiler do it would change results in the last bits.
# Never add -ffast-math for the same reason.
CXX      ?= g++
CXXFLAGS ?= -O3 -march=native
CXXFLAGS += -std=c++17 -Wall -Wextra -ffp-contract=off -fno-fast-math -I.

HDR = $(shell find common search_spaces search_algorithms -name '*.hpp')

# search spaces (instance loaders)
SPACES_SRC = search_spaces/tsptw/tsptw_instance.cpp search_spaces/motsp/motsp_instance.cpp \
             search_spaces/mocvrp/mocvrp_instance.cpp

# algorithms (Pareto-NRPA and Pareto-MCTS are header-only: templates over the search space)
BASELINES_SRC = search_algorithms/ga_base.cpp search_algorithms/nsga2.cpp search_algorithms/sms_emoa.cpp \
                search_algorithms/moead.cpp search_algorithms/pareto_local_search.cpp

# BUILD: output folder. Binaries use -march=native, so build them on the machine that runs them
# (e.g. make BUILD=build/$(hostname) on a shared file system).
BUILD ?= build

all: $(BUILD)/pareto_nrpa $(BUILD)/pareto_mcts $(BUILD)/moo_baselines

$(BUILD)/pareto_nrpa: apps/pareto_nrpa_main.cpp $(SPACES_SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ apps/pareto_nrpa_main.cpp $(SPACES_SRC)

$(BUILD)/pareto_mcts: apps/pareto_mcts_main.cpp $(SPACES_SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ apps/pareto_mcts_main.cpp $(SPACES_SRC)

$(BUILD)/moo_baselines: apps/moo_baselines_main.cpp $(SPACES_SRC) $(BASELINES_SRC) $(HDR)
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -o $@ apps/moo_baselines_main.cpp $(SPACES_SRC) $(BASELINES_SRC)

clean:
	rm -rf build

.PHONY: all clean
