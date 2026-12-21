#pragma once
#include "../../core/engine.hpp"
#include <memory>

namespace baremetal::muse_glimmer {

std::unique_ptr<ModelEngine> create_muse_glimmer_engine();

} // namespace baremetal::muse_glimmer
