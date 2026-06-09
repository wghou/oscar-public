# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from worldsim._src.modules.selective_activation_checkpoint import SACConfig

__all__ = ["MinimalV1LVGDiT", "SACConfig"]


def __getattr__(name):
    if name == "MinimalV1LVGDiT":
        from worldsim._src.predict2.networks.minimal_lvg_v1_dit import MinimalV1LVGDiT

        return MinimalV1LVGDiT
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
