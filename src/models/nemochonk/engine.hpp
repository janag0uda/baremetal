#pragma once
#include "../../core/engine.hpp"
#include <memory>

namespace baremetal {

std::unique_ptr<ModelEngine> create_nemochonk_engine();

} // namespace baremetal
