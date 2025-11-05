#!/usr/bin/env python3
"""
Main GUI for Nix Configuration Manager using PySide6.

Features:
- Load /etc/nixos/configuration.nix and all its resolved imports
  using nix_merger.resolve_imports_python.
- Show each file in its own tab (oldConfigTabs = read-only current state,
  newConfigTabs = editable proposed next state).
- Let user describe desired changes in natural language.
- Send ALL current files + user request to the LLM.
- LLM returns JSON describing only the files that need updates.
- For each updated file:
    * merge current content + llm patch using nix_merger.merge_configs_python
    * show result in that file's tab in newConfigTabs.
- Apply button writes modified tabs back to disk (with .backup).
"""

import asyncio
import sys
import os
import json

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QMessageBox,
    QTextBrowser,
    QFrame,
)
from PySide6.QtCore import QThread, Signal, Slot

from projectx_ui import Ui_MainWindow
from services.llm_generator import LLMGenerator
from services.validator import NixValidator
import nix_merger


class LLMWorker(QThread):
    """
    Background worker for LLM generation so the UI doesn't freeze.
    It just takes a prepared full prompt string.
    """
    finished = Signal(str)
    error = Signal(str)

    def __init__(self, full_prompt: str):
        super().__init__()
        self.full_prompt = full_prompt
        self.llm_generator = LLMGenerator()

    def run(self):
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)

            result = loop.run_until_complete(
                self.llm_generator.generate_nix_config(self.full_prompt)
            )

            loop.run_until_complete(self.llm_generator.close())
            loop.close()

            self.finished.emit(result)
        except Exception as e:
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    """Main application window."""

    def __init__(self):
        super().__init__()
        self.ui = Ui_MainWindow()
        self.ui.setupUi(self)
        self.setStyleSheet("""
    /* === Base Window === */
    QMainWindow, QWidget {
        background-color: #121212;
        color: #E0E0E0;
        font-family: 'Rubik', 'Noto Sans', 'Segoe UI', sans-serif;
        font-size: 11pt;
        border: none;
    }

    /* === Labels === */
    QLabel {
        color: #E0E0E0;
        font-size: 12pt;
        font-weight: 500;
        margin-bottom: 4px;
    }

    /* === Text Inputs === */
    QTextEdit, QTextBrowser {
        background-color: #1E1E1E;
        color: #E0E0E0;
        border: 1px solid #333333;
        border-radius: 10px;
        padding: 8px;
        font-family: 'Fira Code', 'JetBrains Mono', 'Courier New', monospace;
        font-size: 10.5pt;
        selection-background-color: #16A085;
        selection-color: #FFFFFF;
    }

    /* === Tab Widgets === */
    QTabWidget::pane {
        border: 1px solid #333333;
        border-radius: 8px;
        background-color: #1E1E1E;
    }

    QTabBar::tab {
        background-color: #2A2A2A;
        color: #CCCCCC;
        padding: 6px 14px;
        border-top-left-radius: 8px;
        border-top-right-radius: 8px;
        margin: 1px;
        font-size: 10.5pt;
    }

    QTabBar::tab:selected {
        background-color: #16A085;
        color: #FFFFFF;
        font-weight: 600;
    }

    QTabBar::tab:hover {
        background-color: #1ABC9C;
        color: #FFFFFF;
    }

    /* === Buttons === */
    QPushButton {
        background-color: #1E1E1E;
        color: #E0E0E0;
        border: 1px solid #333333;
        border-radius: 10px;
        padding: 8px 16px;
        font-size: 11pt;
        font-weight: 500;
        transition: background-color 0.3s ease;
    }

    QPushButton:hover {
        background-color: #16A085;
        border-color: #16A085;
        color: #FFFFFF;
    }

    QPushButton:pressed {
        background-color: #0E6655;
        border-color: #0E6655;
    }

    QPushButton:disabled {
        background-color: #2A2A2A;
        color: #777777;
        border: 1px solid #2A2A2A;
    }

    /* === Frames (no visible borders) === */
    QFrame {
        border: none;
        background-color: transparent;
    }

    /* === Scrollbars === */
    QScrollBar:vertical, QScrollBar:horizontal {
        background: #1E1E1E;
        border: none;
        border-radius: 5px;
        width: 10px;
        margin: 0px;
    }

    QScrollBar::handle {
        background: #333333;
        border-radius: 5px;
    }

    QScrollBar::handle:hover {
        background: #16A085;
    }

    QScrollBar::add-line, QScrollBar::sub-line {
        height: 0px;
        width: 0px;
    }

    /* === Status bar === */
    QStatusBar {
        background: #1E1E1E;
        color: #AAAAAA;
        border-top: 1px solid #333333;
    }
""")


        # State
        self.validator = NixValidator()
        self.llm_worker = None
        self.root_config_path = "/etc/nixos/configuration.nix"
        self.config_files = {}        # path -> file content (str)
        self.new_configs_widgets = {} # path -> QTextBrowser widget in newConfigTabs
        self.path_by_basename = {}    # "configuration.nix" -> "/etc/nixos/configuration.nix"

        # Connect UI buttons
        self.ui.generateButton.clicked.connect(self.on_generate_clicked)
        self.ui.apply_button.clicked.connect(self.on_apply_clicked)
        self.ui.cancel_button.clicked.connect(self.on_cancel_clicked)
        self.ui.resetButton.clicked.connect(self.on_cancel_clicked)

        # Initial load of files into tabs
        self.load_all_configs()
        self.update_button_states()

    # -------------------------------------------------------------------------
    # LOADING AND TAB SETUP
    # -------------------------------------------------------------------------

    def load_all_configs(self):
        """
        1. Ask nix_merger to resolve all imports from root_config_path.
        2. Read them all.
        3. Create/refresh tabs in oldConfigTabs (read-only) and newConfigTabs (editable).
        """
        try:
            if not os.path.exists(self.root_config_path):
                self._create_basic_config()

            print(f"🔍 Resolving imports for: {self.root_config_path}")
            resolved_paths = nix_merger.resolve_imports_python(self.root_config_path)

            # Ensure the root file is present first
            if self.root_config_path not in resolved_paths:
                resolved_paths.insert(0, self.root_config_path)

            # Reset state
            self.ui.oldConfigTabs.clear()
            self.ui.newConfigTabs.clear()
            self.config_files.clear()
            self.new_configs_widgets.clear()
            self.path_by_basename.clear()

            for path in resolved_paths:
                if not os.path.exists(path):
                    print(f"⚠️ Skipping missing file: {path}")
                    continue

                with open(path, "r", encoding="utf-8") as f:
                    content = f.read()

                self.config_files[path] = content

                basename = os.path.basename(path)
                self.path_by_basename[basename] = path

                # --- OLD CONFIG TAB (read-only current version) ---
                old_browser = QTextBrowser()
                old_browser.setPlainText(content)
                old_browser.setReadOnly(True)
                old_browser.setToolTip(path)
                self.ui.oldConfigTabs.addTab(old_browser, basename)

                # --- NEW CONFIG TAB (future/merged version, user-editable) ---
                new_browser = QTextBrowser()
                new_browser.setReadOnly(False)
                new_browser.setToolTip(path)
                self.ui.newConfigTabs.addTab(new_browser, basename)

                self.new_configs_widgets[path] = new_browser

            print(f"✅ Loaded {len(self.config_files)} configuration files")

        except Exception as e:
            self.show_error_message(
                "Import Resolver Error",
                f"Failed to resolve imports or load configurations:\n\n{str(e)}",
            )

    def _create_basic_config(self):
        """If /etc/nixos/configuration.nix doesn't exist, create a minimal one."""
        os.makedirs(os.path.dirname(self.root_config_path), exist_ok=True)
        basic_config = """{ config, pkgs, ... }:

{
  boot.loader.systemd-boot.enable = true;
  networking.networkmanager.enable = true;
  time.timeZone = "Asia/Kolkata";
  users.users.user = {
    isNormalUser = true;
    extraGroups = [ "networkmanager" "wheel" ];
  };
  environment.systemPackages = with pkgs; [ vim git wget ];
  system.stateVersion = "24.05";
}
"""
        with open(self.root_config_path, "w", encoding="utf-8") as f:
            f.write(basic_config)

    # -------------------------------------------------------------------------
    # PROMPT CONSTRUCTION FOR THE LLM
    # -------------------------------------------------------------------------

    def build_llm_prompt_with_context(self, user_request: str) -> str:
        """
        Build a single prompt string that:
        - Explains what we want.
        - Includes the content of each config file.
        - Ends with the user's request.

        NOTE: SYSTEM_PROMPT (in prompts.py) already teaches the model:
        - to answer with JSON
        - what fields to include
        - not to return unchanged files.

        So here we just give it: "Here are files. Here's what I want."
        """
        parts = []
        parts.append("You are given the current NixOS configuration files.\n")
        parts.append("Each file is shown as:\n")
        parts.append("### FILE: <basename>\n<full file content>\n")
        parts.append("After that, you will get the USER REQUEST.\n")
        parts.append("Respond ONLY with the JSON array described in the system prompt.\n")
        parts.append("\nCURRENT FILES:\n\n")

        for path, content in self.config_files.items():
            basename = os.path.basename(path)
            parts.append(f"### FILE: {basename}\n")
            # we do NOT wrap this in triple backticks because we don't
            # want to confuse the model about the output format.
            parts.append(content.strip())
            parts.append("\n\n")

        parts.append("USER REQUEST:\n")
        parts.append(user_request.strip())
        parts.append("\n\n")
        parts.append(
            "Return ONLY the JSON array of file updates. "
            "Do not include files with no changes."
        )

        return "".join(parts)

    # -------------------------------------------------------------------------
    # LLM GENERATION FLOW
    # -------------------------------------------------------------------------

    @Slot()
    def on_generate_clicked(self):
        """Build prompt, send all file contexts, and start LLM generation."""
        user_request = self.ui.promptInput.toPlainText().strip()
        if not user_request:
            QMessageBox.warning(self, "Input Required", "Please enter a request.")
            return

        full_prompt = self.build_llm_prompt_with_context(user_request)

        self.ui.generateButton.setEnabled(False)
        self.ui.generateButton.setText("Generating...")

        # Clear old LLM tabs
        if hasattr(self.ui, "llmTabs"):
            self.ui.llmTabs.clear()

        self.llm_worker = LLMWorker(full_prompt)
        self.llm_worker.finished.connect(self.on_llm_generation_finished)
        self.llm_worker.error.connect(self.on_llm_generation_error)
        self.llm_worker.start()

    @Slot(str)
    def on_llm_generation_finished(self, llm_raw_output: str):
        """
        LLM returned JSON array with per-file updates:
        [
          {"filename": "configuration.nix", "update": "..."},
          {"filename": "hardware-configuration.nix", "update": "..."}
        ]
        """
        try:
            # Parse the LLM JSON output safely
            updates = None
            try:
                updates = json.loads(llm_raw_output)
            except json.JSONDecodeError:
                cleaned = self._extract_json_array(llm_raw_output)
                updates = json.loads(cleaned)

            if not isinstance(updates, list):
                raise ValueError("LLM output is not a valid JSON array")

            print(f"✅ Parsed {len(updates)} file updates from LLM.")

            # Display updates in llmTabs and merged results in newConfigTabs
            if hasattr(self.ui, "llmTabs"):
                self.ui.llmTabs.clear()

            for entry in updates:
                filename = entry.get("filename")
                update_snippet = entry.get("update", "").strip()

                if not filename or not update_snippet:
                    continue
                if filename not in self.path_by_basename:
                    print(f"⚠️ Skipping unknown file {filename}")
                    continue

                # 1️⃣ Show the raw LLM output in llmTabs
                llm_browser = QTextBrowser()
                llm_browser.setPlainText(update_snippet)
                llm_browser.setReadOnly(True)
                self.ui.llmTabs.addTab(llm_browser, filename)

                # 2️⃣ Merge with the corresponding config file
                path = self.path_by_basename[filename]
                original_text = self.config_files.get(path, "")

                try:
                    merged_config = nix_merger.merge_configs_python(
                        original_text, update_snippet
                    )
                except Exception as merge_err:
                    self.show_error_message(
                        "Merge Error",
                        f"Failed to merge update for {filename}:\n\n{merge_err}",
                    )
                    continue

                # 3️⃣ Show merged output in newConfigTabs
                if path in self.new_configs_widgets:
                    self.new_configs_widgets[path].setPlainText(merged_config)

            self.ui.generateButton.setEnabled(True)
            self.ui.generateButton.setText("Generate")
            self.update_button_states()

        except Exception as e:
            self.show_error_message(
                "Processing Error",
                f"Failed to parse or apply LLM output:\n\n{e}\n\nRaw output:\n{llm_raw_output}",
            )
            self.ui.generateButton.setEnabled(True)
            self.ui.generateButton.setText("Generate")
            self.update_button_states()

    @Slot(str)
    def on_llm_generation_error(self, error_message: str):
        self.show_error_message("LLM Generation Error", error_message)
        self.ui.generateButton.setEnabled(True)
        self.ui.generateButton.setText("Generate")
        self.update_button_states()

    def _extract_json_array(self, text: str) -> str:
        """
        Fallback helper:
        If the model still returned prose or code fences, try to extract
        the first [...] block and use that.
        """
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1 and end > start:
            return text[start : end + 1]
        raise ValueError("Could not locate JSON array in the LLM output.")

    # -------------------------------------------------------------------------
    # APPLY / CANCEL
    # -------------------------------------------------------------------------

    @Slot()
    def on_apply_clicked(self):
        """
        For each tab in newConfigTabs:
        - If it has modified content vs the original, write it to disk.
        - Also create <file>.backup with the original.
        """
        try:
            modified_files = []

            for path, browser in self.new_configs_widgets.items():
                new_text = browser.toPlainText().strip()
                old_text = self.config_files.get(path, "").strip()

                if not new_text:
                    # empty means "leave unchanged"
                    continue
                if new_text == old_text:
                    # identical -> skip
                    continue

                backup_path = f"{path}.backup"

                # Write backup
                with open(backup_path, "w", encoding="utf-8") as f:
                    f.write(old_text)

                # Write new content
                with open(path, "w", encoding="utf-8") as f:
                    f.write(new_text)

                modified_files.append(path)

            if modified_files:
                QMessageBox.information(
                    self,
                    "Saved",
                    "Updated these configuration files:\n\n" + "\n".join(modified_files),
                )
                # Reload everything from disk to reflect final state
                self.load_all_configs()
            else:
                QMessageBox.information(
                    self,
                    "No Changes",
                    "No configuration changes detected.",
                )

            self.update_button_states()

        except Exception as e:
            self.show_error_message("Save Error", str(e))

    @Slot()
    def on_cancel_clicked(self):
        """
        Reset any generated edits by clearing the newConfigTabs.
        This does NOT revert files on disk. It's just wiping staged edits.
        """
        for browser in self.new_configs_widgets.values():
            browser.clear()
        self.update_button_states()

    def update_button_states(self):
        """
        Enable Apply/Cancel if at least one tab in newConfigTabs differs
        from its original config.
        """
        enable_any = any(
            browser.toPlainText().strip()
            and browser.toPlainText().strip() != self.config_files.get(path, "").strip()
            for path, browser in self.new_configs_widgets.items()
        )

        self.ui.apply_button.setEnabled(enable_any)
        self.ui.cancel_button.setEnabled(enable_any)

    # -------------------------------------------------------------------------
    # UTILITIES
    # -------------------------------------------------------------------------

    def show_error_message(self, title: str, message: str):
        QMessageBox.critical(self, title, message)

    def closeEvent(self, event):
        # Clean shutdown of worker thread
        if self.llm_worker and self.llm_worker.isRunning():
            self.llm_worker.terminate()
            self.llm_worker.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
