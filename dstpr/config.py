# Copyright 2026 Stephen Meisenbacher
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import sys

logger = logging.getLogger("DSTPR")

if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

VERSION = "0.4.2"
COPYRIGHT = "© 2026 Stephen Meisenbacher. All rights reserved."
DESCRIPTION = "Domain-specific text preprocessing."

CYAN = "\033[96m"
GREEN = "\033[92m"
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

# Note: Blocks
ART = r"""
 .----------------.  .----------------.  .----------------.  .----------------.  .----------------. 
| .--------------. || .--------------. || .--------------. || .--------------. || .--------------. |
| |  ________    | || |    _______   | || |  _________   | || |   ______     | || |  _______     | |
| | |_   ___ `.  | || |   /  ___  |  | || | |  _   _  |  | || |  |_   __ \   | || | |_   __ \    | |
| |   | |   `. \ | || |  |  (__ \_|  | || | |_/ | | \_|  | || |    | |__) |  | || |   | |__) |   | |
| |   | |    | | | || |   '.___`-.   | || |     | |      | || |    |  ___/   | || |   |  __ /    | |
| |  _| |___.' / | || |  |`\____) |  | || |    _| |_     | || |   _| |_      | || |  _| |  \ \_  | |
| | |________.'  | || |  |_______.'  | || |   |_____|    | || |  |_____|     | || | |____| |___| | |
| |              | || |              | || |              | || |              | || |              | |
| '--------------' || '--------------' || '--------------' || '--------------' || '--------------' |
 '----------------'  '----------------'  '----------------'  '----------------'  '----------------'                                                                                            
"""
SHOW_ART = sys.stdout.isatty() and os.environ.get("DSTPR_NO_BANNER") != "1"
