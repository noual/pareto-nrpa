// Basic types shared by every algorithm and search space.
#pragma once

#include <array>
#include <vector>

// Objective vector (bi-objective, both minimised)
using Obj = std::array<double, 2>;

// Permutation-encoded solution (pymoo X for permutation problems)
using Perm = std::vector<int>;
