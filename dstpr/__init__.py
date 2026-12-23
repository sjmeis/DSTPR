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

import os
import sys
import time
import threading
import re
from .config import ART, SHOW_ART, VERSION, COPYRIGHT, DESCRIPTION, CYAN, GREEN, RESET, BOLD, DIM

class Loader:
    def __init__(self, desc="Loading DSTPR"):
        self.desc = desc
        self.done = False
        self.thread = None

        art_lines = [line.rstrip() for line in ART.strip("\n").split("\n")]
        max_art_len = max(len(li) for li in art_lines)
        self.width = max(64, max_art_len + 4)

    def _animate(self):
        chars = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]
        idx = 0
        while not self.done:
            sys.stdout.write(f"\r  {CYAN}{chars[idx % len(chars)]}{RESET} {self.desc}...")
            sys.stdout.flush()
            idx += 1
            time.sleep(0.08)

    def __enter__(self):
        if SHOW_ART:
            top_bottom = "+" + "-" * (self.width - 2) + "+"
            side = f"{DIM}|{RESET}"
            
            print(f"\n{DIM}{top_bottom}{RESET}")
            
            for line in ART.strip("\n").split("\n"):
                content = line.ljust(self.width - 4)
                print(f"{side} {CYAN}{content}{RESET} {side}")
            
            print(f"{side}" + " " * (self.width - 2) + f"{side}")
            
            welcome_msg = f"Welcome to DSTPR v{VERSION}".center(self.width - 4)
            copyright_msg = COPYRIGHT.center(self.width - 4)
            desc_msg = DESCRIPTION.center(self.width - 4)
            
            print(f"{side} {BOLD}{welcome_msg}{RESET} {side}")
            print(f"{side} {DIM}{copyright_msg}{RESET} {side}")
            print(f"{side} {DIM}{desc_msg}{RESET} {side}")
            print(f"{DIM}{top_bottom}{RESET}\n")
            
            self.thread = threading.Thread(target=self._animate, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.done = True
        if self.thread:
            self.thread.join()
            sys.stdout.write(f"\r   {GREEN}✅ {self.desc}... Ready.{RESET}\n\n")
            sys.stdout.flush()

with Loader():
    os.environ["USE_TORCH"] = "1"
    os.environ["USE_TF"] = "0"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

    try:
        import lzma
    except ImportError:
        from backports import lzma
        sys.modules['lzma'] = lzma

    from dstpr.pipeline import ParallelPreprocessingPipeline
    from dstpr.profiles import DomainProfile, JOB_POSTING_PROFILE
    from dstpr.utils.cli import run_profile_wizard, DEFAULT_STORAGE_DIR
    from dstpr.utils.setup import setup_resources

__all__ = ["ParallelPreprocessingPipeline", "DomainProfile", "JOB_POSTING_PROFILE", "run_profile_wizard", "DEFAULT_STORAGE_DIR", "setup_resources"]