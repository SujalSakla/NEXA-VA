import logging
import time
import re
import os
import json
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from urllib.parse import quote, urlparse
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError as FuturesTimeoutError
import requests
from difflib import SequenceMatcher
from config import TASK_EXECUTION_TIMEOUT
from app.services.decision_types import (
    INTENT_OPEN, INTENT_PLAY, INTENT_CAMERA,
    INTENT_OPEN_WEBCAM, INTENT_CLOSE_WEBCAM,
    INTENT_GENERATE_IMAGE, INTENT_CONTENT,
    INTENT_GOOGLE_SEARCH, INTENT_YOUTUBE_SEARCH,
    INTENT_READ_EXCEL, INTENT_APPEND_EXCEL_ROW, INTENT_UPDATE_EXCEL_RANGE, INTENT_OPEN_EXCEL,
    INTENT_CHAT,
)

logger = logging.getLogger("N.E.X.A")
YOUTUBE_SEARCH_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
YOUTUBE_VIDEO_ID_RE = re.compile(r'"videoId":"([A-Za-z0-9_-]{11})"')
EMAIL_RE = re.compile(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[A-Za-z]{2,}\b")

@dataclass
class TaskResponse:
    text: str = ""
    wopens: List[str] = field(default_factory=list)
    plays: List[str] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    contents: List[str] = field(default_factory=list)
    googlesearches: List[str] = field(default_factory=list)
    youtubesearches: List[str] = field(default_factory=list)
    launched_apps: List[str] = field(default_factory=list)
    launched_browser_profiles: List[dict] = field(default_factory=list)
    app_suggestions: List[str] = field(default_factory=list)
    app_profile_choices: List[dict] = field(default_factory=list)
    missing_apps: List[str] = field(default_factory=list)
    pending_excel_write: Optional[dict] = None
    excel_workbook_choices: List[dict] = field(default_factory=list)
    excel_create_choices: List[dict] = field(default_factory=list)
    excel_context: Optional[dict] = None
    cam: Optional[dict] = None

class TaskExecutor:

    def __init__(self, groq_service=None, excel_service=None):
        self.groq_service = groq_service
        self.excel_service = excel_service
        self._app_index: Dict[str, Dict[str, str]] = {}
        self._app_index_built = False
        self._known_active_chrome_profiles: Dict[str, dict] = {}
        logger.info("[TASK] TaskExecutor initialized (Pollinations.ai for images)")

    def execute(
        self,
        intents: List[tuple],
        chat_history: Optional[List[tuple]] = None,
    ) -> TaskResponse:
        
        response = TaskResponse()

        tasks = []

        for intent_type, payload in intents:

            if intent_type == INTENT_OPEN:
                tasks.append(("wopen", self._do_open, payload))

            elif intent_type == INTENT_PLAY:
                tasks.append(("play", self._do_play, payload))

            elif intent_type == INTENT_GENERATE_IMAGE:
                tasks.append(("image", self._do_generate_image, payload))

            elif intent_type == INTENT_CONTENT:
                tasks.append(("content", lambda p: self._do_content(p, chat_history), payload))

            elif intent_type == INTENT_GOOGLE_SEARCH:
                tasks.append(("google", self._do_google_search, payload))

            elif intent_type == INTENT_YOUTUBE_SEARCH:
                tasks.append(("youtube", self._do_youtube_search, payload))

            elif intent_type == INTENT_READ_EXCEL:
                tasks.append(("excel_read", self._do_read_excel, payload))

            elif intent_type == INTENT_OPEN_EXCEL:
                tasks.append(("excel_open", self._do_open_excel, payload))

            elif intent_type in (INTENT_APPEND_EXCEL_ROW, INTENT_UPDATE_EXCEL_RANGE):
                response.pending_excel_write = self._prepare_excel_write(intent_type, payload)
                if response.pending_excel_write and not response.pending_excel_write.get("error"):
                    response.excel_context = {
                        "workbook": response.pending_excel_write.get("workbook", ""),
                        "sheet_name": response.pending_excel_write.get("sheet_name", ""),
                    }

            elif intent_type == INTENT_OPEN_WEBCAM:
                response.cam = {"action": "open"}
                response.text = "Opening the webcam for you."

            elif intent_type == INTENT_CLOSE_WEBCAM:
                response.cam = {"action": "close"}
                response.text = "Webcam closed."

            elif intent_type == INTENT_CAMERA:
                response.cam = {"action": "open"}
                response.text = "Opening your webcam. Once it's on, send your message again and I'll describe what I see."
            
            elif intent_type == INTENT_CHAT:
                pass

        if not tasks:

            if not response.text and not response.cam:
                response.text = "I'm not sure what you'd like me to do. Could you clarify?"

            return response

        t0 = time.perf_counter()
        failed_tags = []

        try:

            with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as executor:
                futures = {
                    executor.submit(fn, p): (tag, fn, p)
                    for tag, fn, p in tasks
                }

                for future in as_completed(futures, timeout=TASK_EXECUTION_TIMEOUT):
                    tag, fn, payload = futures[future]

                    try:
                        result = future.result()
                        if tag == "wopen" and result:
                            if isinstance(result, dict):
                                kind = result.get("kind")
                                if kind == "url" and result.get("url"):
                                    response.wopens.append(result["url"])
                                elif kind == "app" and result.get("name"):
                                    response.launched_apps.append(result["name"])
                                    browser_profile = result.get("browser_profile")
                                    if browser_profile:
                                        response.launched_browser_profiles.append(browser_profile)
                                elif kind == "app_suggestions":
                                    response.app_suggestions.extend(result.get("suggestions", []))
                                elif kind == "app_profile_choice":
                                    response.app_profile_choices.append(result)
                                elif kind == "app_not_found" and result.get("query"):
                                    response.missing_apps.append(result["query"])
                            else:
                                response.wopens.append(result)

                        elif tag == "play" and result:
                            response.plays.append(result)

                        elif tag == "image" and result:
                            response.images.append(result)

                        elif tag == "content" and result:
                            response.contents.append(result)

                        elif tag == "google" and result:
                            response.googlesearches.append(result)

                        elif tag == "youtube" and result:
                            response.youtubesearches.append(result)

                        elif tag == "excel_read" and result:
                            response.contents.append(result)
                            response.text = f"{response.text}\n\n{result}".strip() if response.text else result
                            if not response.excel_context:
                                response.excel_context = self._excel_context_from_payload(payload)

                        elif tag == "excel_open" and result:
                            if isinstance(result, dict):
                                kind = result.get("kind")
                                if kind == "excel_opened" and result.get("name"):
                                    response.launched_apps.append(result["name"])
                                    if result.get("context"):
                                        response.excel_context = result["context"]
                                elif kind == "excel_workbook_choice":
                                    response.excel_workbook_choices.append(result)
                                elif kind == "excel_create_choice":
                                    response.excel_create_choices.append(result)
                                elif kind == "excel_message" and result.get("text"):
                                    response.text = result["text"]
                            else:
                                response.launched_apps.append(result)

                    except Exception as e:
                        failed_tags.append(tag)
                        err_msg = str(e)[:100]
                        logger.warning("[TASK] Task %s failed: %s", tag, e)
                        
                        if "content_policy" in err_msg.lower() or "safety" in err_msg.lower():
                            if tag == "image":
                                response.text = "I couldn't generate that image â€” it may violate content guidelines."
                        
                        elif not response.text:
                            response.text = f"Something went wrong with that task: {err_msg}"

        except FuturesTimeoutError:
            logger.warning("[TASK] Task execution timed out after %ds", TASK_EXECUTION_TIMEOUT)

            if not response.text:
                response.text = "Some tasks took too long. Please try again."

        elapsed = time.perf_counter() - t0
        logger.info("[TASK] Executed %d tasks in %.2fs (failed: %s)", len(tasks), elapsed, failed_tags or "none")

        if not response.text and response.excel_create_choices:
            response.text = self._build_excel_create_choice_text(response.excel_create_choices[0])

        if not response.text and response.excel_workbook_choices:
            response.text = self._build_excel_workbook_choice_text(response.excel_workbook_choices[0])

        if not response.text:
            parts = self._build_conversational_response(
                response.wopens, response.plays, response.images,
                response.contents, response.googlesearches, response.youtubesearches,
                response.launched_apps, response.app_suggestions, response.app_profile_choices, response.missing_apps,
            )
            response.text = parts if parts else "All done."

        return response

    def _url_to_display_name(self, url: str) -> str:
        u = (url or "").lower()
        mapping = {
            "facebook.com": "Facebook", "instagram.com": "Instagram", "youtube.com": "YouTube",
            "google.com": "Google", "netflix.com": "Netflix", "twitter.com": "Twitter",
            "x.com": "X", "gmail.com": "Gmail", "whatsapp.com": "WhatsApp",
            "linkedin.com": "LinkedIn", "reddit.com": "Reddit", "discord.com": "Discord",
            "spotify.com": "Spotify", "tiktok.com": "TikTok", "amazon.com": "Amazon",
            "github.com": "GitHub", "wikipedia.org": "Wikipedia", "stackoverflow.com": "Stack Overflow",
            "medium.com": "Medium", "notion.so": "Notion", "figma.com": "Figma",
            "canva.com": "Canva", "zoom.us": "Zoom", "drive.google.com": "Google Drive",
            "nexaforeveryone.com": "Nexa for Everyone", "graphy.com": "Graphy",
        }

        for key, name in mapping.items():
            if key in u:
                return name

        try:
            parsed = urlparse(url)
            domain = (parsed.netloc or parsed.path or "").replace("www.", "").split(".")[0]
            return domain.title() if domain else "the link"
        
        except Exception:
            return "the link"

    def _build_conversational_response(
        self,
        wopens: List[str],
        plays: List[str],
        images: List[str],
        contents: List[str],
        googlesearches: List[str],
        youtubesearches: List[str],
        launched_apps: List[str],
        app_suggestions: List[str],
        app_profile_choices: List[dict],
        missing_apps: List[str],
    ) -> str:
        
        parts = []

        if launched_apps:
            if len(launched_apps) == 1:
                parts.append(f"I've launched {launched_apps[0]} for you.")
            else:
                last = launched_apps[-1]
                rest = ", ".join(launched_apps[:-1])
                parts.append(f"I've launched {rest} and {last} for you.")

        if wopens:
            names = [self._url_to_display_name(u) for u in wopens]

            if len(names) == 1:
                parts.append(f"I've opened {names[0]} for you.")

            else:
                last = names[-1]
                rest = ", ".join(names[:-1])
                parts.append(f"I've opened {rest} and {last} for you.")

        if plays:
            parts.append("I've started playing that for you.")
            
        if images:
            count = len(images)
            parts.append(f"I've generated the image{'s' if count > 1 else ''} for you.")

        if googlesearches or youtubesearches:
            parts.append("I've run the search for you.")

        if contents:
            parts.append("I've prepared that for you.")

        if app_suggestions:
            unique = []
            seen = set()
            for name in app_suggestions:
                key = name.lower()
                if key in seen:
                    continue
                seen.add(key)
                unique.append(name)
            preview = ", ".join(unique[:5])
            if preview:
                parts.append(f"I couldn't find an exact app match. Similar apps I found: {preview}.")

        if app_profile_choices:
            choice = app_profile_choices[0]
            profile_names = [p.get("label", "") for p in choice.get("profiles", []) if p.get("label")]
            if profile_names:
                preview = ", ".join(profile_names[:5])
                parts.append(f"Which Chrome profile should I open? I found: {preview}.")

        if missing_apps:
            unique_missing = []
            seen_missing = set()
            for name in missing_apps:
                key = name.lower()
                if key in seen_missing:
                    continue
                seen_missing.add(key)
                unique_missing.append(name)
            if unique_missing:
                preview = ", ".join(unique_missing[:3])
                parts.append(f"I couldn't find a launchable app match for: {preview}.")

        return " ".join(parts) if parts else "Done."

    def _split_excel_range(self, range_text: str):
        raw = (range_text or "").strip()
        if "!" not in raw:
            return ("", "")
        sheet_name, cell_range = raw.split("!", 1)
        return (sheet_name.strip(), cell_range.strip())

    def _excel_context_from_payload(self, payload: dict) -> Optional[dict]:
        workbook = (payload.get("workbook") or "").strip()
        if not workbook:
            return None
        sheet_name = (payload.get("sheet_name") or "").strip()
        if not sheet_name:
            range_name = (payload.get("range") or "").strip()
            if "!" in range_name:
                sheet_name = range_name.split("!", 1)[0].strip()
            elif payload.get("operation") == "append_row":
                sheet_name = range_name.strip()
        context = {"workbook": workbook}
        if sheet_name:
            context["sheet_name"] = sheet_name
        return context

    def _build_excel_workbook_choice_text(self, choice: dict) -> str:
        matches = choice.get("matches", [])
        if not matches:
            return "I found similar Excel files, but I need you to pick one."
        lines = ["I found similar Excel workbooks:"]
        for idx, item in enumerate(matches, start=1):
            lines.append(f"{idx}. {item.get('name', '')}")
        lines.append("Reply with the number, like 2, or say 2nd or 3rd.")
        return "\n".join(lines)

    def _build_excel_create_choice_text(self, choice: dict) -> str:
        workbook = choice.get("workbook", "that workbook")
        return f"I couldn't find {workbook}. Should I create a new Excel workbook with that name?"

    def _do_read_excel(self, payload: dict) -> Optional[str]:
        if not self.excel_service or not self.excel_service.is_available():
            return "Excel automation is not configured yet."

        workbook = (payload.get("workbook") or "").strip()
        range_name = (payload.get("range") or "").strip()
        sheet_name, cell_range = self._split_excel_range(range_name)
        if not workbook or not sheet_name or not cell_range:
            return "I need a workbook and a range, for example: attendance.xlsx Sheet1!A1:C10"

        try:
            values = self.excel_service.read_range(workbook, sheet_name, cell_range)
        except Exception as e:
            logger.warning("[TASK] Excel read failed: %s", e)
            return f"I couldn't read that Excel file: {e}"

        if not values:
            return f"I read {sheet_name}!{cell_range}, but it looks empty."

        preview_rows = []
        for row in values[:5]:
            preview_rows.append(" | ".join(str(cell) for cell in row))
        preview = "\n".join(preview_rows)
        suffix = "\n..." if len(values) > 5 else ""
        return f"Excel data from {workbook} {sheet_name}!{cell_range}:\n{preview}{suffix}"

    def _do_open_excel(self, payload: dict) -> Optional[str]:
        if not self.excel_service or not self.excel_service.is_available():
            return "Excel automation is not configured yet."
        workbook = (payload.get("workbook") or "").strip()
        sheet_name = (payload.get("sheet_name") or "").strip() or None
        create_sheet_name = (payload.get("create_sheet_name") or "").strip()
        request_text = (payload.get("request") or payload.get("message") or "").lower()

        if create_sheet_name:
            workbook = workbook or f"{create_sheet_name}.xlsx"
            try:
                self.excel_service.create_sheet(workbook, create_sheet_name)
                opened = self.excel_service.open_workbook(workbook, create_sheet_name, create_if_missing=True)
            except Exception as e:
                logger.warning("[TASK] Excel create/open failed: %s", e)
                return {"kind": "excel_message", "text": f"I couldn't create that Excel sheet: {e}"}
            if opened:
                return {
                    "kind": "excel_opened",
                    "name": f"Excel ({workbook})",
                    "context": {"workbook": workbook, "sheet_name": create_sheet_name},
                }
            return {"kind": "excel_message", "text": f"I created {create_sheet_name} in {workbook}, but I couldn't open Excel."}

        if not workbook:
            return {"kind": "excel_message", "text": "Please tell me which Excel workbook to open."}

        exact_path = self.excel_service.resolve_existing_workbook_path(workbook)
        if exact_path:
            opened = self.excel_service.open_workbook_path(exact_path, sheet_name)
            if opened:
                context = {"workbook": exact_path.name}
                if sheet_name:
                    context["sheet_name"] = sheet_name
                return {
                    "kind": "excel_opened",
                    "name": f"Excel ({exact_path.name})",
                    "context": context,
                }
            return {"kind": "excel_message", "text": f"I found {exact_path.name}, but I couldn't open it."}

        if "create " in request_text:
            try:
                self.excel_service.ensure_workbook(workbook)
                opened = self.excel_service.open_workbook(workbook, sheet_name, create_if_missing=True)
            except Exception as e:
                logger.warning("[TASK] Excel create/open failed: %s", e)
                return {"kind": "excel_message", "text": f"I couldn't create that Excel workbook: {e}"}
            if opened:
                context = {"workbook": workbook}
                if sheet_name:
                    context["sheet_name"] = sheet_name
                return {
                    "kind": "excel_opened",
                    "name": f"Excel ({workbook})",
                    "context": context,
                }
            return {"kind": "excel_message", "text": f"I created {workbook}, but I couldn't open it in Excel."}

        matches = self.excel_service.find_workbook_matches(workbook)
        if matches:
            return {
                "kind": "excel_workbook_choice",
                "requested": workbook,
                "matches": matches,
                "sheet_name": sheet_name,
            }

        return {
            "kind": "excel_create_choice",
            "workbook": workbook,
            "sheet_name": sheet_name,
        }

    def _prepare_excel_write(self, intent_type: str, payload: dict) -> Optional[dict]:
        if not self.excel_service or not self.excel_service.is_available():
            return {"error": "Excel automation is not configured yet."}

        workbook = (payload.get("workbook") or "").strip()
        range_name = (payload.get("range") or "").strip()
        sheet_name, cell_range = self._split_excel_range(range_name)
        operation = (payload.get("operation") or "").strip()

        if intent_type == INTENT_APPEND_EXCEL_ROW or operation == "append_row":
            values = payload.get("values") or []
            target_sheet = range_name or sheet_name
            if not workbook or not target_sheet or not values:
                return {"error": "I need a workbook, sheet name, and row values, for example: append to expenses.xlsx Expenses: Tea, 20, Paid"}
            return {
                "intent": intent_type,
                "operation": "append_row",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "values": values,
                "summary": f"Append one row to {workbook} -> {target_sheet}: {', '.join(values)}",
            }

        if operation == "update_by_lookup":
            lookup_column = (payload.get("lookup_column") or "").strip()
            lookup_value = (payload.get("lookup_value") or "").strip()
            target_column = (payload.get("target_column") or "").strip()
            target_value = (payload.get("value") or "").strip()
            target_sheet = (payload.get("sheet_name") or sheet_name or "").strip()
            if not workbook or not target_sheet or not lookup_column or not lookup_value or not target_column or not target_value:
                return {"error": "I need the workbook, sheet, target column, value, and the row condition for that Excel update."}
            return {
                "intent": intent_type,
                "operation": "update_by_lookup",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "lookup_column": lookup_column,
                "lookup_value": lookup_value,
                "target_column": target_column,
                "value": target_value,
                "summary": f"Update {target_column} to {target_value} in {workbook} -> {target_sheet} where {lookup_column} is {lookup_value}",
            }

        if operation == "apply_formula":
            formula_type = (payload.get("formula_type") or "").strip().lower()
            column_index = payload.get("column_index")
            target_sheet = (payload.get("sheet_name") or sheet_name or "").strip()
            if not workbook or not target_sheet or not formula_type or not column_index:
                return {"error": "I need the workbook, sheet, column, and formula type for that Excel formula."}
            return {
                "intent": intent_type,
                "operation": "apply_formula",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "column_index": column_index,
                "formula_type": formula_type,
                "summary": f"Apply a {formula_type} formula on column {column_index} in {workbook} -> {target_sheet}",
            }

        if operation == "set_cell_by_position":
            row_number = payload.get("row_number")
            column_number = payload.get("column_number")
            value = (payload.get("value") or "").strip()
            target_sheet = (payload.get("sheet_name") or sheet_name or "").strip()
            if not workbook or not target_sheet or not row_number or not column_number or not value:
                return {"error": "I need the workbook, sheet, row, column, and value for that Excel update."}
            cell_ref = self._column_number_to_letter(int(column_number)) + str(int(row_number))
            return {
                "intent": intent_type,
                "operation": "update_range",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "range": cell_ref,
                "values": [[value]],
                "summary": f"Update {workbook} -> {target_sheet}!{cell_ref} to: {value}",
            }

        if operation == "highlight_row":
            row_number = payload.get("row_number")
            target_sheet = (payload.get("sheet_name") or sheet_name or "").strip()
            if not workbook or not target_sheet or not row_number:
                return {"error": "I need the workbook, sheet, and row number to highlight that Excel row."}
            return {
                "intent": intent_type,
                "operation": "highlight_row",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "row_number": int(row_number),
                "summary": f"Highlight row {int(row_number)} in {workbook} -> {target_sheet}",
            }

        if operation == "set_row_values":
            row_number = payload.get("row_number")
            target_sheet = (payload.get("sheet_name") or sheet_name or "").strip()
            values = payload.get("values") or []
            if not workbook or not target_sheet or not row_number or not values:
                return {"error": "I need the workbook, sheet, row number, and header values for that Excel update."}
            return {
                "intent": intent_type,
                "operation": "set_row_values",
                "workbook": workbook,
                "sheet_name": target_sheet,
                "row_number": int(row_number),
                "values": values,
                "summary": f"Set row {int(row_number)} in {workbook} -> {target_sheet} to: {', '.join(values)}",
            }

        if intent_type == INTENT_UPDATE_EXCEL_RANGE:
            value = (payload.get("value") or "").strip()
            if not workbook or not sheet_name or not cell_range or not value:
                return {"error": "I need a workbook, target range, and value, for example: update expenses.xlsx Expenses!B2 = Paid"}
            return {
                "intent": intent_type,
                "operation": "update_range",
                "workbook": workbook,
                "sheet_name": sheet_name,
                "range": cell_range,
                "values": [[value]],
                "summary": f"Update {workbook} -> {sheet_name}!{cell_range} to: {value}",
            }

        return None

    def execute_excel_write(self, pending: dict) -> str:
        if not pending:
            return "There is no pending Excel change to execute."

        if pending.get("error"):
            return pending["error"]

        if not self.excel_service or not self.excel_service.is_available():
            return "Excel automation is not configured yet."

        try:
            if pending.get("operation") == "append_row" or pending.get("intent") == INTENT_APPEND_EXCEL_ROW:
                self.excel_service.append_row(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    pending.get("values", []),
                )
                return f"Done. I appended a new row to {pending.get('workbook')} -> {pending.get('sheet_name')}."

            if pending.get("operation") == "update_by_lookup":
                cell_ref = self.excel_service.update_cell_where(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    pending.get("lookup_column", ""),
                    pending.get("lookup_value", ""),
                    pending.get("target_column", ""),
                    pending.get("value", ""),
                )
                return (
                    f"Done. I updated {pending.get('target_column')} in {pending.get('workbook')} -> "
                    f"{pending.get('sheet_name')} at {cell_ref}."
                )

            if pending.get("operation") == "apply_formula":
                cell_ref = self.excel_service.apply_column_formula(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    pending.get("column_index"),
                    pending.get("formula_type", ""),
                )
                return (
                    f"Done. I applied the {pending.get('formula_type')} formula in "
                    f"{pending.get('workbook')} -> {pending.get('sheet_name')} at {cell_ref}."
                )

            if pending.get("operation") == "highlight_row":
                self.excel_service.highlight_row(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    int(pending.get("row_number", 0)),
                )
                return (
                    f"Done. I highlighted row {pending.get('row_number')} in "
                    f"{pending.get('workbook')} -> {pending.get('sheet_name')}."
                )

            if pending.get("operation") == "set_row_values":
                self.excel_service.set_row_values(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    int(pending.get("row_number", 0)),
                    pending.get("values", []),
                )
                return (
                    f"Done. I set row {pending.get('row_number')} in "
                    f"{pending.get('workbook')} -> {pending.get('sheet_name')}."
                )

            if pending.get("operation") == "update_range" or pending.get("intent") == INTENT_UPDATE_EXCEL_RANGE:
                self.excel_service.update_range(
                    pending.get("workbook"),
                    pending.get("sheet_name", ""),
                    pending.get("range", ""),
                    pending.get("values", []),
                )
                return f"Done. I updated {pending.get('workbook')} -> {pending.get('sheet_name')}!{pending.get('range')}."

        except Exception as e:
            logger.warning("[TASK] Excel write failed: %s", e)
            return f"I couldn't update that Excel file: {e}"

        return "I couldn't execute that Excel action."

    def execute_excel_open_choice(self, pending: dict, index: int) -> Tuple[str, Optional[dict]]:
        if not self.excel_service or not self.excel_service.is_available():
            return ("Excel automation is not configured yet.", None)

        matches = pending.get("matches", [])
        if index < 0 or index >= len(matches):
            return ("That workbook choice is out of range.", None)

        selected = matches[index]
        path = Path(selected.get("path", ""))
        if not path.exists():
            return ("I couldn't find that Excel file anymore.", None)

        opened = self.excel_service.open_workbook_path(path, pending.get("sheet_name"))
        if not opened:
            return (f"I found {path.name}, but I couldn't open it.", None)

        context = {"workbook": path.name}
        sheet_name = (pending.get("sheet_name") or "").strip()
        if sheet_name:
            context["sheet_name"] = sheet_name
        return (f"Successfully launched Excel with {path.name}.", context)

    def execute_excel_create_choice(self, pending: dict) -> Tuple[str, Optional[dict]]:
        if not self.excel_service or not self.excel_service.is_available():
            return ("Excel automation is not configured yet.", None)

        workbook = (pending.get("workbook") or "").strip()
        sheet_name = (pending.get("sheet_name") or "").strip()
        if not workbook:
            return ("I need a workbook name to create the Excel file.", None)

        try:
            self.excel_service.ensure_workbook(workbook)
            opened = self.excel_service.open_workbook(workbook, sheet_name or None, create_if_missing=True)
        except Exception as e:
            return (f"I couldn't create that Excel workbook: {e}", None)

        if not opened:
            return (f"I created {workbook}, but I couldn't open it in Excel.", None)

        context = {"workbook": workbook}
        if sheet_name:
            context["sheet_name"] = sheet_name
        return (f"Successfully created and launched Excel with {workbook}.", context)

    def _column_number_to_letter(self, column_number: int) -> str:
        number = max(1, int(column_number))
        letters = []
        while number > 0:
            number, remainder = divmod(number - 1, 26)
            letters.append(chr(65 + remainder))
        return "".join(reversed(letters))

    def _validate_url(self, url: str) -> Optional[str]:

        if not url or len(url) > 2048:
            return None
        u = url.strip()

        if not u.startswith("http"):
            u = "https://" + u

        try:
            parsed = urlparse(u)
            
            if parsed.scheme not in ("http", "https"):
                logger.warning("[TASK] Rejected non-http URL: %s", u[:50])
                return None
            return u
        
        except Exception:
            return None

    def _do_open(self, payload: dict):
        query = (payload.get("query", payload.get("message", "")) or "").strip()
        url = (payload.get("url") or "").strip()

        if query:
            app_result = self._try_launch_local_app(query)
            if app_result and app_result.get("kind") in {"app", "app_profile_choice"}:
                return app_result
            app_not_found = app_result
        else:
            app_not_found = None

        valid_url = self._validate_url(url) if url else None

        if valid_url and query and self._wants_chrome(query):
            chrome_profiles = self._get_chrome_profiles()
            selected = self._match_chrome_profile(query, chrome_profiles)
            if selected:
                launched = self.launch_urls_in_chrome_profile(selected["directory"], [valid_url])
                if launched:
                    return {
                        "kind": "app",
                        "name": f'Google Chrome ({selected["label"]})',
                        "browser_profile": selected,
                    }
            elif len(chrome_profiles) > 1:
                return {
                    "kind": "app_profile_choice",
                    "app": "Google Chrome",
                    "profiles": chrome_profiles,
                    "urls": [valid_url],
                }
            elif len(chrome_profiles) == 1:
                launched = self.launch_urls_in_chrome_profile(chrome_profiles[0]["directory"], [valid_url])
                if launched:
                    return {
                        "kind": "app",
                        "name": f'Google Chrome ({chrome_profiles[0]["label"]})',
                        "browser_profile": chrome_profiles[0],
                    }

        if valid_url:
            return {"kind": "url", "url": valid_url}

        if query and self._looks_like_web_target(query):
            fallback_url = self._validate_url(query)
            if fallback_url:
                return {"kind": "url", "url": fallback_url}

        return app_not_found

    def _looks_like_web_target(self, query: str) -> bool:
        q = (query or "").strip().lower()
        if not q:
            return False
        if q.startswith(("http://", "https://")) or "." in q:
            return True
        return q in {
            "youtube", "google", "gmail", "facebook", "instagram", "netflix",
            "linkedin", "github", "reddit", "spotify", "amazon", "maps",
        }

    def _wants_chrome(self, query: str) -> bool:
        q = (query or "").lower()
        return "chrome" in q

    def _try_launch_local_app(self, query: str):
        chrome_profiles = self._get_chrome_profiles()
        chrome_selected = self._match_chrome_profile(query, chrome_profiles) if self._wants_chrome(query) else None
        if chrome_selected and self._find_chrome_executable():
            launched = self.launch_chrome_profile(chrome_selected["directory"])
            if launched:
                return {
                    "kind": "app",
                    "name": f'Google Chrome ({chrome_selected["label"]})',
                    "browser_profile": chrome_selected,
                }

        match, suggestions = self._find_local_app(query)
        if match:
            if self._is_chrome_app(match, query):
                profiles = chrome_profiles
                selected = chrome_selected
                if selected:
                    launched = self.launch_chrome_profile(selected["directory"])
                    if launched:
                        return {
                            "kind": "app",
                            "name": f'Google Chrome ({selected["label"]})',
                            "browser_profile": selected,
                        }
                elif len(profiles) > 1:
                    return {
                        "kind": "app_profile_choice",
                        "app": "Google Chrome",
                        "profiles": profiles,
                    }

            launched = self._launch_app_target(match["target"])
            if launched:
                return {"kind": "app", "name": match["name"]}
        if suggestions:
            return {"kind": "app_suggestions", "suggestions": suggestions}
        return {"kind": "app_not_found", "query": query}

    def _find_local_app(self, query: str) -> Tuple[Optional[Dict[str, str]], List[str]]:
        self._ensure_app_index()
        normalized = self._normalize_app_name(query)
        if not normalized:
            return (None, [])

        if normalized in self._app_index:
            return (self._app_index[normalized], [])

        contains_matches = []
        for key, item in self._app_index.items():
            if normalized in key or key in normalized:
                score = SequenceMatcher(None, normalized, key).ratio()
                contains_matches.append((score, item))

        if contains_matches:
            contains_matches.sort(key=lambda x: x[0], reverse=True)
            best_score, best_item = contains_matches[0]
            if best_score >= 0.55:
                return (best_item, [])

        scored = []
        for key, item in self._app_index.items():
            score = SequenceMatcher(None, normalized, key).ratio()
            if score >= 0.58:
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        if scored and scored[0][0] >= 0.72:
            return (scored[0][1], [])

        preferred_items = [item for score, item in scored if item.get("source") != "path" and score >= 0.58]
        fallback_items = [item for score, item in scored if item.get("source") == "path" and score >= 0.78]
        suggestion_pool = preferred_items if preferred_items else fallback_items

        suggestions = []
        seen = set()
        for item in suggestion_pool[:5]:
            name = item["name"]
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            suggestions.append(name)
        return (None, suggestions)

    def _normalize_app_name(self, name: str) -> str:
        normalized = (name or "").lower().strip()
        normalized = re.sub(r"\b(?:open|launch|start|run|the|app|application|please|can you)\b", " ", normalized)
        normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def _ensure_app_index(self):
        if self._app_index_built:
            return

        index: Dict[str, Dict[str, str]] = {}

        def add_entry(name: str, target: str, source: str):
            norm = self._normalize_app_name(name)
            if not norm or norm in index:
                return
            index[norm] = {"name": name, "target": target, "source": source}

        manual_aliases = {
            "Command Prompt": "cmd.exe",
            "CMD": "cmd.exe",
            "PowerShell": "powershell.exe",
            "Windows PowerShell": "powershell.exe",
            "Notepad": "notepad.exe",
            "Calculator": "calc.exe",
            "Paint": "mspaint.exe",
            "WordPad": "write.exe",
            "File Explorer": "explorer.exe",
            "Explorer": "explorer.exe",
            "Task Manager": "taskmgr.exe",
            "Registry Editor": "regedit.exe",
            "Settings": "ms-settings:",
            "Control Panel": "control.exe",
            "Snipping Tool": "snippingtool.exe",
        }
        for name, target in manual_aliases.items():
            add_entry(name, target, "manual")

        start_menu_dirs = [
            Path(os.environ.get("PROGRAMDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
            Path(os.environ.get("APPDATA", "")) / "Microsoft" / "Windows" / "Start Menu" / "Programs",
        ]

        for base_dir in start_menu_dirs:
            if not base_dir.exists():
                continue
            for pattern in ("*.lnk", "*.appref-ms", "*.url", "*.exe"):
                for path in base_dir.rglob(pattern):
                    stem = path.stem.strip()
                    if not stem:
                        continue
                    add_entry(stem, str(path), "startmenu")

        path_dirs = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
        for folder in path_dirs:
            folder_path = Path(folder)
            if not folder_path.exists() or not folder_path.is_dir():
                continue
            try:
                for exe_path in folder_path.glob("*.exe"):
                    add_entry(exe_path.stem, str(exe_path), "path")
            except Exception:
                continue

        self._app_index = index
        self._app_index_built = True
        logger.info("[TASK] Built local app index with %d entries", len(index))

    def _is_chrome_app(self, match: Dict[str, str], query: str) -> bool:
        name = (match.get("name") or "").lower()
        q = (query or "").lower()
        return "chrome" in name or "chrome" in q

    def _get_chrome_profiles(self) -> List[dict]:
        local_state_path = Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data" / "Local State"
        if not local_state_path.exists():
            return []

        try:
            data = json.loads(local_state_path.read_text(encoding="utf-8"))
        except Exception as e:
            logger.warning("[TASK] Failed to read Chrome Local State: %s", e)
            return []

        info_cache = (((data.get("profile") or {}).get("info_cache")) or {})
        profiles = []

        for directory, info in info_cache.items():
            label = (info.get("name") or directory or "").strip()
            shortcut = (info.get("shortcut_name") or "").strip()
            user_name = (info.get("user_name") or "").strip()
            gaia_name = (info.get("gaia_name") or "").strip()
            hosted_domain = (info.get("hosted_domain") or "").strip()
            aliases = {
                label.lower(),
                directory.lower(),
                shortcut.lower(),
                user_name.lower(),
                gaia_name.lower(),
            }
            if hosted_domain and hosted_domain != "NO_HOSTED_DOMAIN":
                aliases.add(hosted_domain.lower())
            aliases = {a for a in aliases if a}
            profiles.append({
                "label": label,
                "directory": directory,
                "shortcut_name": shortcut,
                "user_name": user_name,
                "aliases": sorted(aliases),
            })

        profiles.sort(key=lambda p: p["label"].lower())
        return profiles

    def get_known_active_chrome_profiles(self) -> List[dict]:
        profiles = list(self._known_active_chrome_profiles.values())
        profiles.sort(key=lambda p: p.get("label", "").lower())
        return profiles

    def _mark_chrome_profile_active(self, profile: dict):
        directory = (profile or {}).get("directory")
        if not directory:
            return
        self._known_active_chrome_profiles[directory] = {
            "label": profile.get("label", directory),
            "directory": directory,
            "shortcut_name": profile.get("shortcut_name", ""),
            "user_name": profile.get("user_name", ""),
            "aliases": profile.get("aliases", []),
        }

    def _match_chrome_profile(self, query: str, profiles: List[dict]) -> Optional[dict]:
        q = (query or "").lower().strip()
        if not q:
            return None

        normalized_q = re.sub(r"[^a-z0-9@._ -]+", " ", q)
        normalized_q = re.sub(r"\b(?:open|launch|start|use|with|the|one|chrome|profile)\b", " ", normalized_q)
        normalized_q = re.sub(r"\s+", " ", normalized_q).strip()
        query_tokens = {tok for tok in re.split(r"[^a-z0-9]+", normalized_q) if len(tok) >= 3}

        best = None
        best_score = 0.0

        for profile in profiles:
            for alias in profile.get("aliases", []):
                if not alias:
                    continue
                if alias in normalized_q or normalized_q in alias:
                    score = SequenceMatcher(None, normalized_q, alias).ratio()
                    if score > best_score:
                        best = profile
                        best_score = score
                        continue

                alias_tokens = {tok for tok in re.split(r"[^a-z0-9]+", alias) if len(tok) >= 3}
                if query_tokens and alias_tokens and query_tokens.intersection(alias_tokens):
                    score = 0.8 + (0.01 * len(query_tokens.intersection(alias_tokens)))
                    if score > best_score:
                        best = profile
                        best_score = score

        if best:
            return best

        for profile in profiles:
            for alias in profile.get("aliases", []):
                score = SequenceMatcher(None, normalized_q, alias).ratio()
                if score > best_score:
                    best = profile
                    best_score = score

        return best if best_score >= 0.55 else None

    def _find_chrome_executable(self) -> Optional[str]:
        candidates = [
            Path(os.environ.get("PROGRAMFILES", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("PROGRAMFILES(X86)", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
            Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return str(candidate)
        resolved = shutil.which("chrome.exe")
        return resolved

    def launch_chrome_profile(self, profile_directory: str) -> bool:
        chrome_exe = self._find_chrome_executable()
        if not chrome_exe or not profile_directory:
            return False
        try:
            subprocess.Popen(
                [chrome_exe, f'--profile-directory={profile_directory}'],
                close_fds=True,
            )
            profile = next((p for p in self._get_chrome_profiles() if p.get("directory") == profile_directory), None)
            if profile:
                self._mark_chrome_profile_active(profile)
            return True
        except Exception as e:
            logger.warning("[TASK] Failed to launch Chrome profile '%s': %s", profile_directory, e)
            return False

    def launch_urls_in_chrome_profile(self, profile_directory: str, urls: List[str]) -> bool:
        chrome_exe = self._find_chrome_executable()
        safe_urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))]
        if not chrome_exe or not profile_directory or not safe_urls:
            return False
        try:
            subprocess.Popen(
                [chrome_exe, f'--profile-directory={profile_directory}', *safe_urls],
                close_fds=True,
            )
            profile = next((p for p in self._get_chrome_profiles() if p.get("directory") == profile_directory), None)
            if profile:
                self._mark_chrome_profile_active(profile)
            return True
        except Exception as e:
            logger.warning("[TASK] Failed to launch URLs in Chrome profile '%s': %s", profile_directory, e)
            return False

    def _launch_app_target(self, target: str) -> bool:
        if not target:
            return False

        try:
            if target.startswith("ms-settings:"):
                os.startfile(target)
                return True

            if os.path.exists(target):
                os.startfile(target)
                return True

            resolved = shutil.which(target)
            if resolved:
                subprocess.Popen([resolved], close_fds=True)
                return True

            subprocess.Popen([target], close_fds=True)
            return True
        except Exception as e:
            logger.warning("[TASK] Failed to launch app target '%s': %s", target, e)
            return False

    def _do_play(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        if not query:
            return "https://www.youtube.com"
        video_url = self._resolve_youtube_watch_url(query)
        if video_url:
            return video_url
        return f"https://www.youtube.com/results?search_query={quote(query, safe='')}"

    def _resolve_youtube_watch_url(self, query: str) -> Optional[str]:
        search_url = f"https://www.youtube.com/results?search_query={quote(query, safe='')}"

        try:
            response = requests.get(
                search_url,
                headers=YOUTUBE_SEARCH_HEADERS,
                timeout=15,
            )
            response.raise_for_status()
        except Exception as e:
            logger.warning("[TASK] YouTube lookup failed for '%s': %s", query[:80], e)
            return None

        match = YOUTUBE_VIDEO_ID_RE.search(response.text)
        if not match:
            logger.warning("[TASK] No YouTube videoId found for '%s'", query[:80])
            return None

        video_id = match.group(1)
        watch_url = f"https://www.youtube.com/watch?v={video_id}&autoplay=1"
        logger.info("[TASK] Resolved YouTube play query '%s' -> %s", query[:80], video_id)
        return watch_url

    def _do_generate_image(self, payload: dict) -> Optional[tuple]:
        """Returns (pollinations_url, image_bytes) or None on failure."""
        prompt = (payload.get("prompt", payload.get("message", "")) or "").strip()

        if len(prompt) < 3:
            logger.warning("[TASK] Image prompt too short (< 3 chars)")
            return None

        prompt = prompt[:4000]
        t0 = time.perf_counter()

        result = self._generate_pollinations(prompt)

        if result:
            logger.info("[TASK] Pollinations image downloaded in %.2fs", time.perf_counter() - t0)
            return result

        logger.warning("[TASK] Image generation failed")
        return None

    def _generate_pollinations(self, prompt: str) -> Optional[tuple]:
        """Download the generated image and return (url, bytes), or None on failure."""
        import httpx
        encoded_prompt = quote(prompt, safe='')
        api_url = (
            f"https://image.pollinations.ai/prompt/{encoded_prompt}"
            f"?model=flux&width=1024&height=1024&nologo=true&private=true&enhance=true&safe=false"
        )
        logger.info("[TASK] Fetching Pollinations image: %s", api_url[:120])
        for attempt in range(3):
            try:
                with httpx.Client(timeout=60, follow_redirects=True) as client:
                    resp = client.get(api_url)
                if resp.status_code == 200 and resp.content:
                    content_type = resp.headers.get("content-type", "")
                    if "image" in content_type or len(resp.content) > 1000:
                        logger.info("[TASK] Pollinations image fetched (%d bytes)", len(resp.content))
                        return (api_url, resp.content)
                logger.warning("[TASK] Pollinations attempt %d: status=%d", attempt + 1, resp.status_code)
            except Exception as e:
                logger.warning("[TASK] Pollinations attempt %d failed: %s", attempt + 1, e)
            time.sleep(2)
        return None

    def _do_content(self, payload: dict, chat_history: Optional[List[tuple]] = None) -> Optional[str]:
        prompt = (payload.get("prompt", payload.get("message", "")) or "").strip()
        
        if not prompt or not self.groq_service:
            return None
        content_question = f"Write the following. Be thorough and well-structured. Return only the requested content, no preamble.\n\n{prompt}"
        
        try:
            out = self.groq_service.get_response(
                question=content_question,
                chat_history=chat_history or [],
                key_start_index=0,
            )
            
            if not out or len(out.strip()) < 10:
                logger.warning("[TASK] Content generation returned empty or very short result")
                return None
            return out
        
        except Exception as e:
            logger.warning("[TASK] Content generation error: %s", e)
        return None

    def _do_google_search(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        if not query:
            return None
        return f"https://www.google.com/search?q={quote(query, safe='')}"

    def _do_youtube_search(self, payload: dict) -> Optional[str]:
        query = (payload.get("query", payload.get("message", "")) or "").strip()[:500]
        if not query or query.lower() in {"youtube", "youtube.com", "www.youtube.com"}:
            return "https://www.youtube.com"
        return f"https://www.youtube.com/results?search_query={quote(query, safe='')}"

    def is_email_send_request(self, message: str) -> bool:
        m = (message or "").lower()
        if not m:
            return False
        has_email_context = any(x in m for x in [" email", "email ", "gmail", "mail "])
        has_send_context = any(x in m for x in ["send", "compose", "draft", "write"])
        return has_email_context and has_send_context

    def extract_recipient_email(self, text: str) -> Optional[str]:
        raw = (text or "").strip()
        if not raw:
            return None

        direct = EMAIL_RE.search(raw)
        if direct:
            return direct.group(0).lower()

        normalized = raw.lower().strip()
        normalized = re.sub(r"\b(?:email(?: address)? is|mail(?: id)? is|send to|to)\b", " ", normalized)
        normalized = re.sub(r"\bat\b", "@", normalized)
        normalized = re.sub(r"\bdot\b", ".", normalized)
        normalized = normalized.replace("(at)", "@").replace("[at]", "@")
        normalized = normalized.replace("(dot)", ".").replace("[dot]", ".")
        normalized = re.sub(r"[^a-z0-9@._%+\-]", "", normalized)

        if EMAIL_RE.fullmatch(normalized):
            return normalized
        return None

    def build_gmail_compose_url(self, recipient: str, subject: str, body: str) -> str:
        to = quote((recipient or "").strip(), safe="")
        su = quote((subject or "").strip(), safe="")
        body_q = quote((body or "").strip(), safe="")
        return f"https://mail.google.com/mail/?view=cm&fs=1&tf=1&to={to}&su={su}&body={body_q}"

    def generate_email_draft(
        self,
        request_text: str,
        chat_history: Optional[List[tuple]] = None,
    ) -> dict:
        prompt = (request_text or "").strip()
        if not prompt:
            return {"subject": "Draft Email", "body": ""}

        fallback_subject = self._fallback_email_subject(prompt)

        if not self.groq_service:
            return {
                "subject": fallback_subject,
                "body": prompt,
            }

        draft_prompt = (
            "Write a ready-to-send email draft.\n"
            "Return EXACTLY in this format:\n"
            "SUBJECT: <subject line>\n"
            "BODY:\n"
            "<email body only>\n\n"
            "Rules:\n"
            "- Keep the email professional unless the user explicitly wants casual tone.\n"
            "- Do not include placeholders like [Name] unless the user asked for them.\n"
            "- Do not include any commentary before or after the format.\n"
            "- The body should be complete and properly formatted for Gmail.\n\n"
            f"User request:\n{prompt}"
        )

        try:
            out = self.groq_service.get_response(
                question=draft_prompt,
                chat_history=chat_history or [],
                key_start_index=0,
            )
            parsed = self._parse_email_draft(out)
            if parsed["body"].strip():
                return parsed
        except Exception as e:
            logger.warning("[TASK] Email draft generation error: %s", e)

        return {
            "subject": fallback_subject,
            "body": prompt,
        }

    def _parse_email_draft(self, text: str) -> dict:
        raw = (text or "").strip()
        if not raw:
            return {"subject": "Draft Email", "body": ""}

        subject = ""
        body = raw

        match = re.search(r"SUBJECT:\s*(.+?)(?:\n|$)", raw, re.I)
        if match:
            subject = match.group(1).strip()

        body_match = re.search(r"BODY:\s*(.*)$", raw, re.I | re.S)
        if body_match:
            body = body_match.group(1).strip()

        if not subject:
            subject = self._fallback_email_subject(raw)

        return {
            "subject": subject[:180].strip() or "Draft Email",
            "body": body.strip(),
        }

    def _fallback_email_subject(self, prompt: str) -> str:
        cleaned = re.sub(r"\s+", " ", (prompt or "").strip())
        cleaned = re.sub(r"^(write|draft|compose|send)\s+(an?\s+)?email\s*", "", cleaned, flags=re.I)
        cleaned = cleaned[:120].strip(" .:-")
        return cleaned[:80] if cleaned else "Draft Email"

