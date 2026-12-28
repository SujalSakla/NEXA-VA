import base64
import json
import logging
import re
import time
from pathlib import Path
from typing import List, Optional, Dict, Iterator, Any, Union
import uuid
import threading
from config import CHATS_DATA_DIR, CAMERA_CAPTURES_DIR, MAX_CHAT_HISTORY_TURNS, GROQ_API_KEYS
from app.models import ChatMessage
from app.services.groq_service import GroqService
from app.services.realtime_service import RealtimeGroqService
from app.services.brain_service import BrainService
from app.services.decision_types import ( CATEGORY_GENERAL, CATEGORY_REALTIME, CATEGORY_CAMERA, CATEGORY_TASK, CATEGORY_MIXED, HEAVY_INTENTS, INSTANT_INTENTS)
from app.services.task_executor import TaskExecutor, TaskResponse
from app.services.task_manager import TaskManager
from app.services.vision_service import VisionService
from app.utils.key_rotation import get_next_key_pair

CAMERA_BYPASS_TOKEN = "TTCAMTOKENTT"

def _save_camera_image(img_base64: str, session_id: str) -> Optional[Path]:

    if not img_base64 or not CAMERA_CAPTURES_DIR:
        return None
    
    raw = img_base64.split(",", 1)[-1] if "," in img_base64 else img_base64

    try:

        data = base64.b64decode(raw)
        if len(data) < 1000:
            logger.warning("[VISION] Captured image very small (%d bytes), may be invalid", len(data))
        ts = time.strftime("%Y%m%d_%H%M%S", time.localtime())
        safe_id = (session_id or "").replace("/", "_")[:16] or "unknown"
        filename = f"cam_{safe_id}_{ts}.jpg"
        path = CAMERA_CAPTURES_DIR / filename
        path.write_bytes(data)
        logger.info("[VISION] Saved camera capture: %s (%d bytes) -> %s", path.name, len(data), path)
        return path
    
    except Exception as e:
        logger.warning("[VISION] Failed to save camera image: %s", e)
        return None

logger = logging.getLogger("N.E.X.A")
NEXA_BRAIN_SEARCH_TIMEOUT = 15
SAVE_EVERY_N_CHUNKS = 5

class ChatService:

    def __init__(
        self,
        groq_service: GroqService,
        realtime_service: RealtimeGroqService = None,
        brain_service=None,
        task_executor: TaskExecutor = None,
        vision_service: VisionService = None,
        task_manager: TaskManager = None,
    ):
        
        self.groq_service = groq_service
        self.realtime_service = realtime_service
        self.brain_service = brain_service
        self.task_executor = task_executor
        self.vision_service = vision_service
        self.task_manager = task_manager
        self.sessions: Dict[str, List[ChatMessage]] = {}
        self.session_states: Dict[str, Dict[str, Any]] = {}
        self._save_lock = threading.Lock()

    def load_session_from_disk(self, session_id: str) -> bool:

        safe_session_id = session_id.replace("-", "").replace(" ", "_")
        filename = f"chat_{safe_session_id}.json"
        filepath = CHATS_DATA_DIR / filename

        if not filepath.exists():
            return False

        try:
            with open(filepath, "r", encoding="utf-8") as f:
                chat_dict = json.load(f)

            messages = []

            for msg in chat_dict.get("messages", []):
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                role = role if role in ("user", "assistant") else "user"
                content = msg.get("content")
                content = content if isinstance(content, str) else str(content or "")
                messages.append(ChatMessage(role=role, content=content))

            self.sessions[session_id] = messages
            return True
        
        except Exception as e:
            logger.warning("Failed to load session %s from disk: %s", session_id, e)
            return False

    def validate_session_id(self, session_id: str) -> bool:

        if not session_id or not session_id.strip():
            return False
        
        if "\0" in session_id:
            return False

        if ".." in session_id or "/" in session_id or "\\" in session_id:
            return False
        
        if len(session_id) > 255:
            return False
        
        return True

    def get_or_create_session(self, session_id: Optional[str] = None) -> str:

        t0 = time.perf_counter()

        if not session_id:
            new_session_id = str(uuid.uuid4())
            self.sessions[new_session_id] = []
            self.session_states[new_session_id] = {}
            logger.info("[TIMING] session_get_or_create: %.3fs (new)", time.perf_counter() - t0)
            return new_session_id

        if not self.validate_session_id(session_id):
            raise ValueError(
                f"Invalid session_id format: {session_id}. Session ID must be non-empty, "
                "not contain path traversal characters, and be under 255 characters.")

        if session_id in self.sessions:
            self.session_states.setdefault(session_id, {})
            logger.info("[TIMING] session_get_or_create: %.3fs (memory)", time.perf_counter() - t0)
            return session_id

        if self.load_session_from_disk(session_id):
            self.session_states.setdefault(session_id, {})
            logger.info("[TIMING] session_get_or_create: %.3fs (disk)", time.perf_counter() - t0)
            return session_id

        self.sessions[session_id] = []
        self.session_states[session_id] = {}
        logger.info("[TIMING] session_get_or_create: %.3fs (new_id)", time.perf_counter() - t0)
        return session_id

    def add_message(self, session_id: str, role: str, content: str):

        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append(ChatMessage(role=role, content=content))

    def get_chat_history(self, session_id: str) -> List[ChatMessage]:
        return self.sessions.get(session_id, [])

    def _get_session_state(self, session_id: str) -> Dict[str, Any]:
        return self.session_states.setdefault(session_id, {})

    def _is_email_confirm_yes(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "yes", "y", "yes send", "send", "send it", "send this",
            "looks good", "looks good send", "okay send", "ok send",
            "proceed", "confirm", "confirm send",
        }

    def _is_email_confirm_no(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "no", "n", "dont send", "don't send", "wait", "stop",
            "edit", "change it", "modify", "revise",
        }

    def _is_song_confirm_yes(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "yes", "y", "play", "play it", "yes play", "yes play it",
            "go ahead", "open it", "play this",
        }

    def _is_song_confirm_no(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "no", "n", "dont play", "don't play", "cancel", "stop",
        }

    def _is_excel_confirm_yes(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return bool(re.match(r"^(yes|y|yeah|yep|sure|ok|okay|confirm)\b", normalized)) or normalized in {
            "do it", "go ahead", "append it", "update it", "create it", "create", "yes create", "create new"
        }

    def _is_excel_confirm_no(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return bool(re.match(r"^(no|n|nope)\b", normalized)) or normalized in {"cancel", "stop", "dont do it", "don't do it"}

    def _is_explicit_play_request(self, text: str) -> bool:
        t = (text or "").lower()
        return any(
            phrase in t for phrase in (
                "play ", "play the ", "play this ", "put on ", "open youtube",
                "search youtube", "on youtube", "start playing",
            )
        )

    def _is_excel_mode_start(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "start excel mode", "open excel mode", "launch excel mode", "enable excel mode",
            "go to excel mode", "switch to excel mode",
        }

    def _is_excel_mode_stop(self, text: str) -> bool:
        normalized = " ".join((text or "").lower().strip().split())
        return normalized in {
            "close excel mode", "exit excel mode", "stop excel mode", "disable excel mode",
            "leave excel mode",
        }

    def _get_excel_mode_context(self, session_id: str) -> Dict[str, Any]:
        return self._get_session_state(session_id).setdefault("excel_mode_context", {})

    def _set_excel_mode(self, session_id: str, enabled: bool) -> str:
        state = self._get_session_state(session_id)
        state["excel_mode"] = enabled
        if enabled:
            context = state.get("last_excel_context") or {}
            mode_context = self._get_excel_mode_context(session_id)
            if context.get("workbook"):
                mode_context["workbook"] = context["workbook"]
            if context.get("sheet_name"):
                mode_context["sheet_name"] = context["sheet_name"]
            if context.get("selected_row"):
                mode_context["selected_row"] = context["selected_row"]
            return "Excel mode is on. I'll keep track of your workbook, sheet, and selection context until you close Excel mode."
        return "Excel mode is off. I'm back to normal mode now."

    def _remember_excel_context(self, session_id: str, context: Optional[Dict[str, Any]]) -> None:
        if not context:
            return
        workbook = (context.get("workbook") or "").strip()
        if not workbook:
            return
        saved = {"workbook": workbook}
        sheet_name = (context.get("sheet_name") or "").strip()
        if sheet_name:
            saved["sheet_name"] = sheet_name
        if context.get("selected_row"):
            saved["selected_row"] = int(context["selected_row"])
        self._get_session_state(session_id)["last_excel_context"] = saved
        if self._get_session_state(session_id).get("excel_mode"):
            mode_context = self._get_excel_mode_context(session_id)
            mode_context.update(saved)

    def _apply_excel_context_to_intents(self, session_id: str, intents: List[tuple]) -> List[tuple]:
        state = self._get_session_state(session_id)
        context = dict(state.get("last_excel_context") or {})
        if state.get("excel_mode"):
            context.update(self._get_excel_mode_context(session_id))
        workbook = (context.get("workbook") or "").strip()
        sheet_name = (context.get("sheet_name") or "").strip()
        enriched = []

        for intent_type, payload in intents:
            updated = dict(payload)
            if intent_type in {"read excel", "append excel row", "update excel range", "open excel"}:
                if not (updated.get("workbook") or "").strip() and workbook:
                    updated["workbook"] = workbook

                if intent_type == "append excel row" and not (updated.get("range") or "").strip() and sheet_name:
                    updated["range"] = sheet_name
                    updated["sheet_name"] = sheet_name

                if intent_type == "update excel range" and not (updated.get("sheet_name") or "").strip() and sheet_name:
                    updated["sheet_name"] = sheet_name

                if intent_type == "read excel" and not (updated.get("range") or "").strip() and sheet_name:
                    updated["range"] = f"{sheet_name}!A1"
            enriched.append((intent_type, updated))

        return enriched

    def _handle_excel_mode_command(
        self,
        session_id: str,
        user_message: str,
    ) -> Optional[Iterator[Union[str, Dict[str, Any]]]]:
        if not self.task_executor:
            return None

        text = (user_message or "").strip()
        lower = text.lower()
        state = self._get_session_state(session_id)
        mode_context = self._get_excel_mode_context(session_id)
        context = dict(state.get("last_excel_context") or {})
        context.update(mode_context)
        workbook = (context.get("workbook") or "").strip()
        sheet_name = (context.get("sheet_name") or "").strip()

        row_match = re.search(r"\b(\d+)(?:st|nd|rd|th)?\s+row\b", lower)
        word_rows = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
        selected_row = None
        if row_match:
            selected_row = int(row_match.group(1))
        else:
            for word, value in word_rows.items():
                if f"{word} row" in lower:
                    selected_row = value
                    break

        def _parse_headers(raw_text: str) -> List[str]:
            match = re.search(r"(?:columns(?:\s+names)?|headers?)\s+like\s+(.+)$", raw_text, re.I)
            if not match:
                return []
            body = match.group(1).strip(" .")
            if "," in body:
                items = [part.strip() for part in body.split(",") if part.strip()]
            else:
                normalized_body = re.sub(r"\band\b", ",", body, flags=re.I)
                items = [part.strip() for part in normalized_body.split(",") if part.strip()]
                if len(items) == 1:
                    tokens = items[0].split()
                    combined = []
                    i = 0
                    while i < len(tokens):
                        if i + 1 < len(tokens) and tokens[i].lower() == "total" and tokens[i + 1].lower() == "marks":
                            combined.append("total marks")
                            i += 2
                        else:
                            combined.append(tokens[i])
                            i += 1
                    items = combined
            return [item for item in items if item]

        header_values = _parse_headers(text)
        if header_values and ("header row" in lower or "columns like" in lower or "column names like" in lower):
            target_row = selected_row or mode_context.get("selected_row") or 1
            if not workbook:
                response_text = "Excel mode is on, but I need a workbook first before I can create those headers."
                def _gen():
                    self.sessions[session_id][-1].content = response_text
                    yield {"_activity": {"event": "routing", "route": "task"}}
                    yield {"_activity": {"event": "tasks_executing", "message": "Preparing Excel header row..."}}
                    yield response_text
                    self.save_chat_session(session_id)
                return _gen()
            else:
                if not sheet_name:
                    sheet_name = "Sheet1"
                mode_context["workbook"] = workbook
                mode_context["sheet_name"] = sheet_name
                mode_context["selected_row"] = int(target_row)
                pending = self.task_executor._prepare_excel_write(
                    "update excel range",
                    {
                        "workbook": workbook,
                        "sheet_name": sheet_name,
                        "operation": "set_row_values",
                        "row_number": int(target_row),
                        "values": header_values,
                    },
                )
                if pending.get("error"):
                    response_text = pending["error"]
                    def _gen():
                        self.sessions[session_id][-1].content = response_text
                        yield {"_activity": {"event": "routing", "route": "task"}}
                        yield {"_activity": {"event": "tasks_executing", "message": "Preparing Excel header row..."}}
                        yield response_text
                        self.save_chat_session(session_id)
                    return _gen()
                else:
                    return self._run_excel_write_immediately(session_id, pending, "Updating Excel header row...")

        if "select" in lower and selected_row:
            if not workbook:
                response_text = "Excel mode is on, but I need a workbook first. Open an Excel workbook and then I can keep the selection context."
            else:
                if not sheet_name:
                    sheet_name = "Sheet1"
                mode_context["workbook"] = workbook
                mode_context["sheet_name"] = sheet_name
                mode_context["selected_row"] = selected_row
                self._remember_excel_context(session_id, {"workbook": workbook, "sheet_name": sheet_name, "selected_row": selected_row})
                response_text = f"I've selected row {selected_row} in {workbook} -> {sheet_name} for the current Excel mode context."

            def _gen():
                self.sessions[session_id][-1].content = response_text
                yield {"_activity": {"event": "routing", "route": "task"}}
                yield {"_activity": {"event": "tasks_executing", "message": "Updating Excel mode selection..."}}
                yield response_text
                self.save_chat_session(session_id)

            return _gen()

        if "highlight" in lower and ("it" in lower or "selected" in lower or "row" in lower):
            row_to_highlight = selected_row or mode_context.get("selected_row")
            if not workbook or not sheet_name:
                response_text = "Excel mode is on, but I need the current workbook and sheet before I can highlight that row."
            elif not row_to_highlight:
                response_text = "I don't have a selected row yet. Say something like 'select third row' first."
            else:
                pending = self.task_executor._prepare_excel_write(
                    "update excel range",
                    {
                        "workbook": workbook,
                        "sheet_name": sheet_name,
                        "operation": "highlight_row",
                        "row_number": int(row_to_highlight),
                    },
                )
                if pending.get("error"):
                    response_text = pending["error"]
                else:
                    mode_context["selected_row"] = int(row_to_highlight)
                    return self._run_excel_write_immediately(session_id, pending, "Highlighting Excel row...")

            def _gen():
                self.sessions[session_id][-1].content = response_text
                yield {"_activity": {"event": "routing", "route": "task"}}
                yield {"_activity": {"event": "tasks_executing", "message": "Preparing Excel highlight..."}}
                yield response_text
                self.save_chat_session(session_id)

            return _gen()

        return None

    def _looks_like_new_excel_request(self, user_message: str) -> bool:
        text = (user_message or "").lower()
        if ".xlsx" in text:
            return True
        if "excel" in text and any(word in text for word in ("open", "create", "sheet", "workbook", "append", "update", "read", "show")):
            return True
        return False

    def _run_excel_write_immediately(
        self,
        session_id: str,
        pending: Dict[str, Any],
        progress_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        text = self.task_executor.execute_excel_write(pending)
        self._remember_excel_context(
            session_id,
            {
                "workbook": pending.get("workbook", ""),
                "sheet_name": pending.get("sheet_name", ""),
                "selected_row": pending.get("row_number"),
            },
        )
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "routing", "route": "task"}}
        yield {"_activity": {"event": "tasks_executing", "message": progress_message}}
        yield text
        self.save_chat_session(session_id)

    def _extract_index_choice(self, text: str, max_items: int) -> Optional[int]:
        normalized = (text or "").lower().strip()
        if not normalized:
            return None

        direct_match = re.search(r"\b(\d+)(?:st|nd|rd|th)?\b", normalized)
        if direct_match:
            index = int(direct_match.group(1))
            if 1 <= index <= max_items:
                return index - 1

        ordinal_words = {
            "first": 0,
            "second": 1,
            "third": 2,
            "fourth": 3,
            "fifth": 4,
        }
        for word, idx in ordinal_words.items():
            if word in normalized and idx < max_items:
                return idx

        return None

    def _handle_pending_song_confirmation(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_song_confirmation")

        if not pending or not self.task_executor:
            return

        song_query = pending.get("query", "").strip()

        if self._is_song_confirm_yes(user_message):
            play_url = self.task_executor._do_play({"query": song_query})
            text = f'I\'ve opened YouTube and started "{song_query}" for you.'
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield {"_activity": {"event": "tasks_executing", "message": "Opening song on YouTube..."}}
            if play_url:
                yield {
                    "_actions": {
                        "wopens": [],
                        "plays": [play_url],
                        "images": [],
                        "contents": [],
                        "googlesearches": [],
                        "youtubesearches": [],
                        "cam": None,
                    }
                }
                yield {"_activity": {"event": "actions_emitted", "message": "song opened on YouTube"}}
            yield text
            state.pop("pending_song_confirmation", None)
            self.save_chat_session(session_id)
            return

        if self._is_song_confirm_no(user_message):
            text = "Alright, I won't play it."
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Song playback cancelled"}}
            yield text
            state.pop("pending_song_confirmation", None)
            self.save_chat_session(session_id)
            return

        text = "Please reply with 'yes' if you want me to play this song, or 'no' if not."
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "tasks_executing", "message": "Waiting for song confirmation"}}
        yield text
        self.save_chat_session(session_id)

    def _handle_pending_excel_write(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_excel_write")

        if not pending or not self.task_executor:
            return

        if self._is_excel_confirm_yes(user_message):
            text = self.task_executor.execute_excel_write(pending)
            self._remember_excel_context(
                session_id,
                {"workbook": pending.get("workbook", ""), "sheet_name": pending.get("sheet_name", "")},
            )
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield {"_activity": {"event": "tasks_executing", "message": "Applying Excel change..."}}
            yield text
            state.pop("pending_excel_write", None)
            self.save_chat_session(session_id)
            return

        if self._is_excel_confirm_no(user_message):
            text = "Alright, I cancelled the Excel update."
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Excel change cancelled"}}
            yield text
            state.pop("pending_excel_write", None)
            self.save_chat_session(session_id)
            return

        text = "Please reply with 'yes' to apply this Excel change, or 'no' to cancel it."
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "tasks_executing", "message": "Waiting for Excel confirmation"}}
        yield text
        self.save_chat_session(session_id)

    def _handle_pending_excel_workbook_choice(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_excel_workbook_choice")

        if not pending or not self.task_executor:
            return

        matches = pending.get("matches", [])
        selected_index = self._extract_index_choice(user_message, len(matches))
        if selected_index is None:
            text = self.task_executor._build_excel_workbook_choice_text(pending)
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Waiting for Excel workbook choice"}}
            yield text
            self.save_chat_session(session_id)
            return

        text, context = self.task_executor.execute_excel_open_choice(pending, selected_index)
        self._remember_excel_context(session_id, context)
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "routing", "route": "task"}}
        yield {"_activity": {"event": "tasks_executing", "message": "Opening selected Excel workbook..."}}
        yield text
        state.pop("pending_excel_workbook_choice", None)
        self.save_chat_session(session_id)

    def _handle_pending_excel_create_choice(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_excel_create_choice")

        if not pending or not self.task_executor:
            return

        if self._is_excel_confirm_yes(user_message):
            text, context = self.task_executor.execute_excel_create_choice(pending)
            self._remember_excel_context(session_id, context)
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield {"_activity": {"event": "tasks_executing", "message": "Creating Excel workbook..."}}
            yield text
            state.pop("pending_excel_create_choice", None)
            self.save_chat_session(session_id)
            return

        if self._is_excel_confirm_no(user_message):
            text = "Alright, I won't create that Excel workbook."
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Excel workbook creation cancelled"}}
            yield text
            state.pop("pending_excel_create_choice", None)
            self.save_chat_session(session_id)
            return

        text = "Please reply with 'yes' if you want me to create that Excel workbook, or 'no' to cancel."
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "tasks_executing", "message": "Waiting for Excel workbook creation confirmation"}}
        yield text
        self.save_chat_session(session_id)

    def _handle_pending_app_profile_choice(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_app_profile_choice")

        if not pending or not self.task_executor:
            return

        profiles = pending.get("profiles", [])
        selected = self.task_executor._match_chrome_profile(user_message, profiles)

        if not selected:
            profile_names = [p.get("label", "") for p in profiles if p.get("label")]
            choices = ", ".join(profile_names[:5])
            text = (
                f"I couldn't match that to a Chrome profile yet. Please choose one of these: {choices}."
            )
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Waiting for Chrome profile choice"}}
            yield text
            self.save_chat_session(session_id)
            return

        urls_to_open = pending.get("urls", [])
        if urls_to_open:
            launched = self.task_executor.launch_urls_in_chrome_profile(
                selected.get("directory", ""),
                urls_to_open,
            )
            opened_urls = launched
        else:
            launched = self.task_executor.launch_chrome_profile(selected.get("directory", ""))
            opened_urls = False

        if launched and opened_urls:
            text = (
                f"Successfully launched Chrome with the {selected.get('label', 'selected')} profile and opened the requested pages there."
            )
        elif launched:
            text = f"Successfully launched Chrome with the {selected.get('label', 'selected')} profile."
        else:
            text = f"I found the {selected.get('label', 'selected')} profile, but Chrome could not be launched."

        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "routing", "route": "task"}}
        yield {"_activity": {"event": "tasks_executing", "message": "Launching Chrome profile..."}}
        yield text
        state.pop("pending_app_profile_choice", None)
        self.save_chat_session(session_id)

    def _route_browser_urls_with_profile(
        self,
        session_id: str,
        instant_response: TaskResponse,
    ) -> Optional[Iterator[Union[str, Dict[str, Any]]]]:
        if not self.task_executor:
            return None

        urls = []
        urls.extend(instant_response.wopens)
        urls.extend(instant_response.googlesearches)
        urls.extend(instant_response.youtubesearches)
        urls.extend(instant_response.plays)
        urls = [u for u in urls if isinstance(u, str) and u.startswith(("http://", "https://"))]

        if not urls:
            return None

        selected_profile = None
        if instant_response.launched_browser_profiles:
            selected_profile = instant_response.launched_browser_profiles[0]

        if selected_profile:
            launched = self.task_executor.launch_urls_in_chrome_profile(
                selected_profile.get("directory", ""),
                urls,
            )
            if launched:
                instant_response.wopens = []
                instant_response.googlesearches = []
                instant_response.youtubesearches = []
                instant_response.plays = []
                instant_response.text = (
                    f"I've launched Chrome with the {selected_profile.get('label', 'selected')} profile and opened the requested pages there."
                )
            return None

        active_profiles = self.task_executor.get_known_active_chrome_profiles()
        if len(active_profiles) == 1:
            launched = self.task_executor.launch_urls_in_chrome_profile(
                active_profiles[0].get("directory", ""),
                urls,
            )
            if launched:
                instant_response.wopens = []
                instant_response.googlesearches = []
                instant_response.youtubesearches = []
                instant_response.plays = []
                instant_response.text = (
                    f"I've opened the requested pages in Chrome with the {active_profiles[0].get('label', 'selected')} profile."
                )
            return None

        if len(active_profiles) > 1:
            self._get_session_state(session_id)["pending_app_profile_choice"] = {
                "app": "Google Chrome",
                "profiles": active_profiles,
                "urls": urls,
            }
            instant_response.wopens = []
            instant_response.googlesearches = []
            instant_response.youtubesearches = []
            instant_response.plays = []
            instant_response.text = (
                "I found multiple open Chrome profiles. Which one should I use to open the requested pages?"
            )
            return None

        profiles = self.task_executor._get_chrome_profiles()
        if len(profiles) == 1:
            launched = self.task_executor.launch_urls_in_chrome_profile(
                profiles[0].get("directory", ""),
                urls,
            )
            if launched:
                instant_response.wopens = []
                instant_response.googlesearches = []
                instant_response.youtubesearches = []
                instant_response.plays = []
                instant_response.text = (
                    f"I've opened the requested pages in Chrome with the {profiles[0].get('label', 'selected')} profile."
                )
        return None

    def _get_email_prompt_from_intents(
        self,
        intents: List[tuple],
        fallback_message: str,
    ) -> str:
        for intent_type, payload in intents:
            if intent_type == "content":
                return (payload.get("prompt") or payload.get("message") or fallback_message).strip()
        return fallback_message.strip()

    def _handle_pending_email_workflow(
        self,
        session_id: str,
        user_message: str,
        chat_history: List[tuple],
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_email")

        if not pending or not self.task_executor:
            return

        recipient = self.task_executor.extract_recipient_email(user_message)

        if not recipient:
            text = (
                "I still need the receiver email address in a valid format. "
                "Please type it carefully, character by character if you want, for example: "
                "a n a n d @ g m a i l . c o m"
            )
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Waiting for recipient email address"}}
            yield text
            self.save_chat_session(session_id)
            return

        draft = self.task_executor.generate_email_draft(
            pending.get("prompt", user_message),
            chat_history=chat_history,
        )
        gmail_url = self.task_executor.build_gmail_compose_url(
            recipient=recipient,
            subject=draft.get("subject", ""),
            body=draft.get("body", ""),
        )
        text = (
            f"I've verified the receiver address format as {recipient} and prepared the Gmail draft. "
            "Please review the draft below first. When you're happy with it, reply with 'yes' or 'send it' and I'll open Gmail with this draft."
        )
        state["pending_email_confirmation"] = {
            "prompt": pending.get("prompt", user_message),
            "recipient": recipient,
            "subject": draft.get("subject", ""),
            "body": draft.get("body", ""),
            "gmail_url": gmail_url,
        }
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "routing", "route": "task"}}
        yield {"_activity": {"event": "tasks_executing", "message": "Preparing Gmail draft..."}}
        yield {
            "_actions": {
                "wopens": [],
                "plays": [],
                "images": [],
                "contents": [f"Subject: {draft.get('subject', '').strip()}\n\n{draft.get('body', '').strip()}"],
                "googlesearches": [],
                "youtubesearches": [],
                "cam": None,
            }
        }
        yield {"_activity": {"event": "actions_emitted", "message": "gmail draft ready for confirmation"}}
        yield text
        state.pop("pending_email", None)
        self.save_chat_session(session_id)

    def _handle_pending_email_confirmation(
        self,
        session_id: str,
        user_message: str,
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        state = self._get_session_state(session_id)
        pending = state.get("pending_email_confirmation")

        if not pending:
            return

        if self._is_email_confirm_yes(user_message):
            gmail_url = pending.get("gmail_url", "")
            text = (
                "Opening Gmail with the verified draft now. Please do one final review inside Gmail and then send it."
            )
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield {"_activity": {"event": "tasks_executing", "message": "Opening Gmail draft..."}}
            yield {
                "_actions": {
                    "wopens": [gmail_url] if gmail_url else [],
                    "plays": [],
                    "images": [],
                    "contents": [],
                    "googlesearches": [],
                    "youtubesearches": [],
                    "cam": None,
                }
            }
            yield {"_activity": {"event": "actions_emitted", "message": "gmail draft opened"}}
            yield text
            state.pop("pending_email_confirmation", None)
            self.save_chat_session(session_id)
            return

        if self._is_email_confirm_no(user_message):
            text = (
                "I haven't opened Gmail yet. Tell me what to change in the draft or share a different receiver address, and I'll update it first."
            )
            self.sessions[session_id][-1].content = text
            state["pending_email"] = {
                "prompt": pending.get("prompt", ""),
                "recipient": pending.get("recipient", ""),
                "subject": pending.get("subject", ""),
                "body": pending.get("body", ""),
            }
            state.pop("pending_email_confirmation", None)
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield {"_activity": {"event": "tasks_executing", "message": "Waiting for draft changes"}}
            yield text
            self.save_chat_session(session_id)
            return

        text = (
            "Please reply with 'yes' to open Gmail with this draft, or 'no' if you want me to revise it first."
        )
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "tasks_executing", "message": "Waiting for send confirmation"}}
        yield text
        self.save_chat_session(session_id)

    def _handle_email_send_request(
        self,
        session_id: str,
        user_message: str,
        chat_history: List[tuple],
        intents: List[tuple],
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        if not self.task_executor:
            return

        email_prompt = self._get_email_prompt_from_intents(intents, user_message)
        recipient = self.task_executor.extract_recipient_email(user_message)
        state = self._get_session_state(session_id)

        yield {"_activity": {"event": "routing", "route": "task"}}

        if not recipient:
            state["pending_email"] = {"prompt": email_prompt}
            text = (
                "I'll prepare the Gmail draft for you. First, send me the receiver email address exactly as it should be used. "
                "You can type it character by character for accuracy, for example: a n a n d @ g m a i l . c o m"
            )
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "tasks_executing", "message": "Waiting for recipient email address"}}
            yield text
            self.save_chat_session(session_id)
            return

        draft = self.task_executor.generate_email_draft(email_prompt, chat_history=chat_history)
        gmail_url = self.task_executor.build_gmail_compose_url(
            recipient=recipient,
            subject=draft.get("subject", ""),
            body=draft.get("body", ""),
        )
        text = (
            f"I've prepared the email draft and verified the receiver address format as {recipient}. "
            "Please review the draft below and reply with 'yes' if you want me to open Gmail with it, or 'no' if you want changes first."
        )
        state["pending_email_confirmation"] = {
            "prompt": email_prompt,
            "recipient": recipient,
            "subject": draft.get("subject", ""),
            "body": draft.get("body", ""),
            "gmail_url": gmail_url,
        }
        state.pop("pending_email", None)
        self.sessions[session_id][-1].content = text
        yield {"_activity": {"event": "tasks_executing", "message": "Preparing Gmail draft..."}}
        yield {
            "_actions": {
                "wopens": [],
                "plays": [],
                "images": [],
                "contents": [f"Subject: {draft.get('subject', '').strip()}\n\n{draft.get('body', '').strip()}"],
                "googlesearches": [],
                "youtubesearches": [],
                "cam": None,
            }
        }
        yield {"_activity": {"event": "actions_emitted", "message": "gmail draft ready for confirmation"}}
        yield text
        self.save_chat_session(session_id)

    def format_history_for_llm(self, session_id: str, exclude_last: bool = False) -> List[tuple]:
        messages = self.get_chat_history(session_id)
        history = []
        messages_to_process = messages[:-1] if exclude_last and messages else messages

        i = 0
        while i < len(messages_to_process) - 1:
            user_msg = messages_to_process[i]
            ai_msg = messages_to_process[i + 1]

            if user_msg.role == "user" and ai_msg.role == "assistant":
                u_content = user_msg.content if isinstance(user_msg.content, str) else str(user_msg.content or "")
                a_content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content or "")
                history.append((u_content, a_content))
                i += 2

            else:
                i += 1

        if len(history) > MAX_CHAT_HISTORY_TURNS:
            history = history[-MAX_CHAT_HISTORY_TURNS:]
        return history

    def process_message(self, session_id: str, user_message: str) -> str:
        logger.info("[GENERAL] Session: %s | User: %.200s", session_id[:12], user_message)
        self.add_message(session_id, "user", user_message)
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info("[GENERAL] History pairs sent to LLM: %d", len(chat_history))
        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain=False)
        response = self.groq_service.get_response(question=user_message, chat_history=chat_history, key_start_index=chat_idx)
        self.add_message(session_id, "assistant", response)
        logger.info("[GENERAL] Response length: %d chars | Preview: %.120s", len(response), response)
        return response

    def process_realtime_message(self, session_id: str, user_message: str) -> str:

        if not self.realtime_service:
            raise ValueError("Realtime service is not initialized. Cannot process realtime queries.")
        
        logger.info("[REALTIME] Session: %s | User: %.200s", session_id[:12], user_message)
        self.add_message(session_id, "user", user_message)
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info("[REALTIME] History pairs sent to LLM: %d", len(chat_history))
        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain=False)
        response = self.realtime_service.get_response(question=user_message, chat_history=chat_history, key_start_index=chat_idx)
        self.add_message(session_id, "assistant", response)
        logger.info("[REALTIME] Response length: %d chars | Preview: %.120s", len(response), response)
        return response

    def process_message_stream(
        self, session_id: str, user_message: str
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        logger.info("[GENERAL-STREAM] Session: %s | User: %.200s", session_id[:12], user_message)
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", "")
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info("[GENERAL-STREAM] History pairs sent to LLM: %d", len(chat_history))

        yield {"_activity": {"event": "query_detected", "message": user_message}}
        yield {"_activity": {"event": "routing", "route": "general"}}
        yield {"_activity": {"event": "streaming_started", "route": "general"}}

        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain=False)
        chunk_count = 0
        t0 = time.perf_counter()

        try:

            for chunk in self.groq_service.stream_response(
                question=user_message, chat_history=chat_history, key_start_index=chat_idx
            ):
                
                if isinstance(chunk, dict):
                    yield chunk
                    continue

                if chunk_count == 0:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    yield {"_activity": {"event": "first_chunk", "route": "general", "elapsed_ms": elapsed_ms}}
                
                self.sessions[session_id][-1].content += chunk
                chunk_count += 1

                if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                    self.save_chat_session(session_id, log_timing=False)
                yield chunk

        finally:
            final_response = self.sessions[session_id][-1].content
            logger.info("[GENERAL-STREAM] Completed | Chunks: %d | Response length: %d chars", chunk_count, len(final_response))
            self.save_chat_session(session_id)

    def process_realtime_message_stream(
        self, session_id: str, user_message: str
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        
        if not self.realtime_service:
            raise ValueError("Realtime service is not initialized.")
        
        logger.info("[REALTIME-STREAM] Session: %s | User: %.200s", session_id[:12], user_message)
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", "")
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)
        logger.info("[REALTIME-STREAM] History pairs sent to LLM: %d", len(chat_history))
        yield {"_activity": {"event": "query_detected", "message": user_message}}
        yield {"_activity": {"event": "routing", "route": "realtime"}}
        yield {"_activity": {"event": "streaming_started", "route": "realtime"}}
        _, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain=False)
        chunk_count = 0
        t0 = time.perf_counter()

        try:
            for chunk in self.realtime_service.stream_response(
                question=user_message, chat_history=chat_history, key_start_index=chat_idx
            ):
                
                if isinstance(chunk, dict):
                    yield chunk
                    continue

                if chunk_count == 0:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    yield {"_activity": {"event": "first_chunk", "route": "realtime", "elapsed_ms": elapsed_ms}}
                
                self.sessions[session_id][-1].content += chunk
                chunk_count += 1

                if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                    self.save_chat_session(session_id, log_timing=False)
                yield chunk

        finally:
            final_response = self.sessions[session_id][-1].content
            logger.info("[REALTIME-STREAM] Completed | Chunks: %d | Response length: %d chars", chunk_count, len(final_response))
            self.save_chat_session(session_id)

    def process_nexa_message_stream(
        self, session_id: str, user_message: str, imgbase64: Optional[str] = None
    ) -> Iterator[Union[str, Dict[str, Any]]]:
        
        t0_nexa = time.perf_counter()
        logger.info("[NEXA-STREAM] Session: %s | User: %.200s | img: %s",
                    session_id[:12], user_message[:80], "yes" if imgbase64 else "no")
        self.add_message(session_id, "user", user_message)
        self.add_message(session_id, "assistant", "")
        chat_history = self.format_history_for_llm(session_id, exclude_last=True)

        yield {"_activity": {"event": "query_detected", "message": user_message}}

        if self._is_excel_mode_start(user_message):
            text = self._set_excel_mode(session_id, True)
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel mode", "elapsed_ms": 0}}
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield text
            self.save_chat_session(session_id)
            return

        if self._is_excel_mode_stop(user_message):
            text = self._set_excel_mode(session_id, False)
            self.sessions[session_id][-1].content = text
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel mode", "elapsed_ms": 0}}
            yield {"_activity": {"event": "routing", "route": "task"}}
            yield text
            self.save_chat_session(session_id)
            return

        if self._get_session_state(session_id).get("pending_excel_write"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel confirmation", "elapsed_ms": 0}}
            yield from self._handle_pending_excel_write(session_id, user_message)
            return

        if self._get_session_state(session_id).get("pending_excel_create_choice"):
            if not self._is_excel_confirm_yes(user_message) and not self._is_excel_confirm_no(user_message) and self._looks_like_new_excel_request(user_message):
                self._get_session_state(session_id).pop("pending_excel_create_choice", None)
            else:
                yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel workbook creation", "elapsed_ms": 0}}
                yield from self._handle_pending_excel_create_choice(session_id, user_message)
                return

        if self._get_session_state(session_id).get("pending_excel_workbook_choice"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel workbook choice", "elapsed_ms": 0}}
            yield from self._handle_pending_excel_workbook_choice(session_id, user_message)
            return

        if self._get_session_state(session_id).get("pending_song_confirmation"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Song confirmation", "elapsed_ms": 0}}
            yield from self._handle_pending_song_confirmation(session_id, user_message)
            return

        if self._get_session_state(session_id).get("pending_app_profile_choice"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "App profile follow-up", "elapsed_ms": 0}}
            yield from self._handle_pending_app_profile_choice(session_id, user_message)
            return

        if self._get_session_state(session_id).get("pending_email_confirmation"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Email confirmation", "elapsed_ms": 0}}
            yield from self._handle_pending_email_confirmation(session_id, user_message)
            return

        if self._get_session_state(session_id).get("pending_email"):
            yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Email follow-up", "elapsed_ms": 0}}
            yield from self._handle_pending_email_workflow(session_id, user_message, chat_history)
            return

        if self._get_session_state(session_id).get("excel_mode"):
            excel_mode_result = self._handle_excel_mode_command(session_id, user_message)
            if excel_mode_result is not None:
                yield {"_activity": {"event": "decision", "query_type": "task", "reasoning": "Excel mode context", "elapsed_ms": 0}}
                yield from excel_mode_result
                return

        if imgbase64 and CAMERA_BYPASS_TOKEN in (user_message or ""):
            yield {"_activity": {"event": "decision", "query_type": "camera", "reasoning": "Image attached", "elapsed_ms": 0}}
            yield {"_activity": {"event": "routing", "route": "vision"}}
            yield {"_activity": {"event": "vision_analyzing", "message": "Analyzing image..."}}
            yield {"_activity": {"event": "streaming_started", "route": "vision"}}
            prompt = (user_message or "").replace(CAMERA_BYPASS_TOKEN, "").strip() or "What do you see in this image?"
            clean_msg = prompt or "What do you see in this image?"

            if self.sessions[session_id]:
                self.sessions[session_id][-2].content = clean_msg
            _save_camera_image(imgbase64, session_id)

            if self.vision_service:
                text = self.vision_service.describe_image(imgbase64, prompt)

            else:
                text = "Vision is not available. Please set GROQ_API_KEY."

            self.sessions[session_id][-1].content = text
            yield text
            self.save_chat_session(session_id)
            return

        brain_idx, chat_idx = get_next_key_pair(len(GROQ_API_KEYS), need_brain=bool(self.brain_service))
        category = CATEGORY_GENERAL
        primary_elapsed_ms = 0
        primary_method = "default"

        if self.brain_service:
            category, primary_method, primary_elapsed_ms = self.brain_service.classify_primary(
                user_message, chat_history, key_index=brain_idx if brain_idx is not None else 0
            )

        yield {"_activity": {"event": "decision", "query_type": category, "reasoning": primary_method.capitalize(), "elapsed_ms": primary_elapsed_ms}}

        if category == CATEGORY_CAMERA:
            yield {"_activity": {"event": "routing", "route": "camera"}}

            if imgbase64:
                yield {"_activity": {"event": "vision_analyzing", "message": "Analyzing image..."}}
                yield {"_activity": {"event": "streaming_started", "route": "vision"}}
                _save_camera_image(imgbase64, session_id)

                if self.vision_service:
                    text = self.vision_service.describe_image(imgbase64, user_message)

                else:
                    text = "Vision is not available. Please set GROQ_API_KEY."
                    
            else:
                text = "Let me take a look..."
                yield {"_actions": {"wopens": [], "plays": [], "images": [], "contents": [],
                                     "googlesearches": [], "youtubesearches": [],
                                     "cam": {"action": "open_and_capture", "resend_message": user_message}}}
                yield {"_activity": {"event": "actions_emitted", "message": "camera (auto-capture)"}}

            self.sessions[session_id][-1].content = text
            yield text
            self.save_chat_session(session_id)
            elapsed_nexa = time.perf_counter() - t0_nexa
            logger.info("[NEXA-STREAM] Camera flow complete in %.2fs", elapsed_nexa)
            return

        if category in (CATEGORY_TASK, CATEGORY_MIXED):
            yield {"_activity": {"event": "routing", "route": "task" if category == CATEGORY_TASK else "mixed"}}

            task_types = []
            task_elapsed_ms = 0
            task_method = "default"
            if self.brain_service:
                task_types, task_method, task_elapsed_ms = self.brain_service.classify_task(
                    user_message, chat_history, key_index=brain_idx if brain_idx is not None else 0
                )
                
            task_name = ", ".join(task_types[:3]) if task_types else "task"
            yield {"_activity": {"event": "intent_classified", "intent": task_name}}

            intents = self.brain_service.extract_task_payloads(user_message, task_types, chat_history) if self.brain_service else []
            intents = self._apply_excel_context_to_intents(session_id, intents)

            if (
                self.task_executor
                and self.task_executor.is_email_send_request(user_message)
                and any(intent_type == "content" for intent_type, _ in intents)
            ):
                yield from self._handle_email_send_request(session_id, user_message, chat_history, intents)
                return

            if (
                len(intents) == 1
                and intents[0][0] == "play"
                and not self._is_explicit_play_request(user_message)
            ):
                song_query = (intents[0][1].get("query") or user_message).strip()
                self._get_session_state(session_id)["pending_song_confirmation"] = {"query": song_query}
                text = f'Do you want me to play "{song_query}" on YouTube?'
                self.sessions[session_id][-1].content = text
                yield {"_activity": {"event": "routing", "route": "task"}}
                yield {"_activity": {"event": "tasks_executing", "message": "Waiting for song confirmation"}}
                yield text
                self.save_chat_session(session_id)
                return

            instant_intents = [(t, p) for t, p in intents if t not in HEAVY_INTENTS]
            heavy_intents = [(t, p) for t, p in intents if t in HEAVY_INTENTS]

            instant_response = TaskResponse()

            if self.task_executor and instant_intents:
                yield {"_activity": {"event": "tasks_executing", "message": f"Running instant tasks..."}}
                instant_response = self.task_executor.execute(instant_intents, chat_history)
                self._route_browser_urls_with_profile(session_id, instant_response)
                yield {"_activity": {"event": "tasks_completed", "message": "Instant tasks done"}}

                if instant_response.pending_excel_write:
                    if instant_response.pending_excel_write.get("error"):
                        instant_response.text = instant_response.pending_excel_write["error"]
                    elif self._get_session_state(session_id).get("excel_mode"):
                        applied_text = self.task_executor.execute_excel_write(instant_response.pending_excel_write)
                        self._remember_excel_context(
                            session_id,
                            {
                                "workbook": instant_response.pending_excel_write.get("workbook", ""),
                                "sheet_name": instant_response.pending_excel_write.get("sheet_name", ""),
                                "selected_row": instant_response.pending_excel_write.get("row_number"),
                            },
                        )
                        instant_response.pending_excel_write = None
                        instant_response.text = applied_text
                    else:
                        self._get_session_state(session_id)["pending_excel_write"] = instant_response.pending_excel_write
                        self._remember_excel_context(
                            session_id,
                            {
                                "workbook": instant_response.pending_excel_write.get("workbook", ""),
                                "sheet_name": instant_response.pending_excel_write.get("sheet_name", ""),
                            },
                        )
                        instant_response.text = (
                            f"{instant_response.pending_excel_write.get('summary', 'Excel change ready.')}. "
                            "Reply with 'yes' to apply it or 'no' to cancel."
                        )

                if instant_response.excel_workbook_choices:
                    self._get_session_state(session_id)["pending_excel_workbook_choice"] = instant_response.excel_workbook_choices[0]

                if instant_response.excel_create_choices:
                    self._get_session_state(session_id)["pending_excel_create_choice"] = instant_response.excel_create_choices[0]

                if instant_response.excel_context:
                    self._remember_excel_context(session_id, instant_response.excel_context)

                if instant_response.app_profile_choices:
                    choice = instant_response.app_profile_choices[0]
                    self._get_session_state(session_id)["pending_app_profile_choice"] = {
                        "app": choice.get("app", "Google Chrome"),
                        "profiles": choice.get("profiles", []),
                    }

                has_instant_actions = (
                    instant_response.wopens or instant_response.plays or
                    instant_response.googlesearches or instant_response.youtubesearches or
                    instant_response.contents or instant_response.cam
                )

                if has_instant_actions:
                    actions = {
                        "wopens": instant_response.wopens,
                        "plays": instant_response.plays,
                        "images": [],
                        "contents": instant_response.contents,
                        "googlesearches": instant_response.googlesearches,
                        "youtubesearches": instant_response.youtubesearches,
                        "cam": instant_response.cam,
                    }

                    action_summary = []
                    if instant_response.wopens: action_summary.append("open")
                    if instant_response.plays: action_summary.append("play")
                    if instant_response.googlesearches or instant_response.youtubesearches: action_summary.append("search")
                    if instant_response.contents: action_summary.append("content")
                    if instant_response.cam: action_summary.append("camera")
                    yield {"_activity": {"event": "actions_emitted", "message": ", ".join(action_summary) or "actions"}}
                    yield {"_actions": actions}

            bg_task_ids = []

            if self.task_manager and heavy_intents:
                yield {"_activity": {"event": "tasks_executing", "message": "Dispatching background tasks..."}}
                
                for intent_type, payload in heavy_intents:
                    task_id = self.task_manager.submit(intent_type, payload, chat_history)
                    bg_task_ids.append({"task_id": task_id, "type": intent_type, "label": payload.get("prompt", payload.get("message", ""))[:100]})
                
                yield {"_activity": {"event": "background_dispatched", "message": f"{len(bg_task_ids)} task(s) in background"}}
            
            elif not self.task_manager and heavy_intents:
                yield {"_activity": {"event": "tasks_executing", "message": f"Running {task_name}..."}}
                sync_response = self.task_executor.execute(heavy_intents, chat_history) if self.task_executor else TaskResponse()
                yield {"_activity": {"event": "tasks_completed", "message": "Tasks completed"}}
                
                if sync_response.images or sync_response.contents:
                    actions = {
                        "wopens": [], "plays": [],
                        "images": sync_response.images,
                        "contents": sync_response.contents,
                        "googlesearches": [], "youtubesearches": [],
                        "cam": None,
                    }
                    yield {"_actions": actions}
                instant_response.text = instant_response.text or sync_response.text

            if category == CATEGORY_MIXED:
                yield {"_activity": {"event": "streaming_started", "route": "mixed"}}
                stream_svc = self.realtime_service if self.realtime_service else self.groq_service
                chunk_count = 0
                t0 = time.perf_counter()

                try:
                    for chunk in stream_svc.stream_response(
                        question=user_message, chat_history=chat_history, key_start_index=chat_idx
                    ):
                        
                        if isinstance(chunk, dict):
                            yield chunk
                            continue

                        if chunk_count == 0:
                            elapsed_ms = int((time.perf_counter() - t0) * 1000)
                            yield {"_activity": {"event": "first_chunk", "route": "mixed", "elapsed_ms": elapsed_ms}}
                        
                        self.sessions[session_id][-1].content += chunk
                        chunk_count += 1
                        
                        if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                            self.save_chat_session(session_id, log_timing=False)
                        yield chunk
                        
                finally:
                    self.save_chat_session(session_id)

                if bg_task_ids:
                    yield {"_background_tasks": bg_task_ids}
                elapsed_nexa = time.perf_counter() - t0_nexa
                logger.info("[NEXA-STREAM] Mixed flow complete in %.2fs | tasks: %s", elapsed_nexa, task_types)
                return

            text_parts = []

            if instant_response.text:
                text_parts.append(instant_response.text)

            if bg_task_ids:
                bg_labels = []

                for bt in bg_task_ids:
                    if bt["type"] == "generate image":
                        bg_labels.append("image generation")
                    elif bt["type"] == "content":
                        bg_labels.append("content writing")
                    else:
                        bg_labels.append(bt["type"])

                text_parts.append(f"I'm working on the {', '.join(bg_labels)} in the background. I'll open it for you when it's ready.")

            text = " ".join(text_parts) if text_parts else "Done."
            self.sessions[session_id][-1].content = text
            yield text

            if bg_task_ids:
                yield {"_background_tasks": bg_task_ids}

            self.save_chat_session(session_id)
            elapsed_nexa = time.perf_counter() - t0_nexa
            logger.info("[NEXA-STREAM] Task flow complete in %.2fs | tasks: %s | bg: %d", elapsed_nexa, task_types, len(bg_task_ids))
            return

        use_realtime = category == CATEGORY_REALTIME and self.realtime_service
        route_name = "realtime" if use_realtime else "general"
        yield {"_activity": {"event": "routing", "route": route_name}}
        yield {"_activity": {"event": "streaming_started", "route": route_name}}

        stream_svc = self.realtime_service if use_realtime else self.groq_service
        chunk_count = 0
        t0 = time.perf_counter()

        try:
            for chunk in stream_svc.stream_response(
                question=user_message, chat_history=chat_history, key_start_index=chat_idx
            ):
                
                if isinstance(chunk, dict):
                    yield chunk
                    continue

                if chunk_count == 0:
                    elapsed_ms = int((time.perf_counter() - t0) * 1000)
                    yield {"_activity": {"event": "first_chunk", "route": route_name, "elapsed_ms": elapsed_ms}}
                
                self.sessions[session_id][-1].content += chunk
                chunk_count += 1
                if chunk_count % SAVE_EVERY_N_CHUNKS == 0:
                    self.save_chat_session(session_id, log_timing=False)
                yield chunk

        finally:
            self.save_chat_session(session_id)

        elapsed_nexa = time.perf_counter() - t0_nexa
        logger.info("[NEXA-STREAM] %s flow complete in %.2fs | chunks: %d", route_name, elapsed_nexa, chunk_count)

    def save_chat_session(self, session_id: str, log_timing: bool = True):

        if session_id not in self.sessions or not self.sessions[session_id]:
            return

        messages = self.sessions[session_id]

        safe_session_id = session_id.replace("-", "").replace(" ", "_")
        filename = f"chat_{safe_session_id}.json"
        filepath = CHATS_DATA_DIR / filename

        chat_dict = {
            "session_id": session_id,
            "messages": [{"role": msg.role, "content": msg.content} for msg in messages]
        }

        max_retries = 3
        last_exc = None

        for attempt in range(max_retries):
            
            try:
                with self._save_lock:
                    t0 = time.perf_counter() if log_timing else 0
                    with open(filepath, "w", encoding="utf-8") as f:
                        json.dump(chat_dict, f, indent=2, ensure_ascii=False)

                    if log_timing:
                        logger.info("[TIMING] save_session_json: %.3fs", time.perf_counter() - t0)
                    return
                
            except OSError as e:
                last_exc = e
                if attempt < max_retries - 1:
                    time.sleep(0.1 * (attempt + 1))

            except Exception as e:
                logger.error("Failed to save chat session %s to disk: %s", session_id, e)
                return
            
        logger.error("Failed to save chat session %s after %d retries: %s", session_id, max_retries, last_exc)

