#pragma once

// Integrator-facing volume entry points. Each estimator also has an independent
// header for consumers that only need collisions or shadow transmittance.
#include "volume/delta_tracking.hpp"
#include "volume/ratio_tracking.hpp"
#include "volume/phase.hpp"
