#pragma once

// What the two-device (tp 2) parts of the Mistral 5 Program need, in one include for
// program/program_impl.h.

#include "core/device.h"
#include "core/device_scope.h"
#include "models/mistral5/execution/tp.h"
#include "ninfer/ops/allreduce.h"
#include "ninfer/ops/peer_mailbox.h"

#include <array>
