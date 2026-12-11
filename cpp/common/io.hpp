// Small file helpers shared by the instance loaders.
#pragma once

#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

inline std::string read_file(const std::string& path, bool binary = false) {
    std::ifstream f(path, binary ? std::ios::binary : std::ios::in);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// Extract nadirs[key] = [a, b] from a nadirs.json file without a JSON library.
inline void load_nadir(const std::string& path, const std::string& key, double out[2]) {
    const std::string s = read_file(path);
    size_t p = s.find("\"" + key + "\"");
    if (p == std::string::npos) throw std::runtime_error("no entry \"" + key + "\" in " + path);
    p = s.find('[', p);
    const char* c = s.c_str() + p + 1;
    char* end;
    out[0] = std::strtod(c, &end);
    c = std::strchr(end, ',') + 1;
    out[1] = std::strtod(c, &end);
}
