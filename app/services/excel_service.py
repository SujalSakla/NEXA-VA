import logging
import os
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from openpyxl import Workbook, load_workbook
from openpyxl.styles import PatternFill
from openpyxl.utils import column_index_from_string, get_column_letter

from config import EXCEL_DEFAULT_WORKBOOK, EXCEL_FILES_DIR

logger = logging.getLogger("N.E.X.A")
XL_MAXIMIZED = -4137
XL_UP = -4162
XL_TO_LEFT = -4159


class ExcelService:
    def __init__(self):
        self.base_dir = EXCEL_FILES_DIR
        self.default_workbook = EXCEL_DEFAULT_WORKBOOK

    def is_available(self) -> bool:
        return True

    def resolve_workbook_path(self, workbook_ref: Optional[str]) -> Path:
        raw = (workbook_ref or "").strip() or self.default_workbook
        if not raw:
            raise ValueError("No workbook was provided and EXCEL_DEFAULT_WORKBOOK is not set.")

        path = Path(raw)
        if not path.suffix:
            path = path.with_suffix(".xlsx")

        if not path.is_absolute():
            path = self.base_dir / path

        path = path.resolve()
        base = self.base_dir.resolve()
        if base not in path.parents and path != base:
            raise ValueError("Workbook path must stay inside database/excel_files.")
        return path

    def resolve_existing_workbook_path(self, workbook_ref: Optional[str]) -> Optional[Path]:
        raw = (workbook_ref or "").strip() or self.default_workbook
        if not raw:
            return None

        exact = self.resolve_workbook_path(raw)
        if exact.exists():
            return exact

        target_name = Path(raw).stem.lower()
        for path in self.list_workbooks():
            if path.stem.lower() == target_name or path.name.lower() == f"{target_name}.xlsx":
                return path
        return None

    def ensure_workbook(self, workbook_ref: Optional[str]) -> Path:
        path = self.resolve_workbook_path(workbook_ref)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            wb = Workbook()
            wb.save(path)
        return path

    def _get_excel_app(self):
        import win32com.client  # type: ignore

        excel = win32com.client.Dispatch("Excel.Application")
        excel.Visible = True
        try:
            excel.WindowState = XL_MAXIMIZED
        except Exception:
            pass
        return excel

    def _open_workbook_com(self, path: Path):
        excel = self._get_excel_app()
        workbook = None
        try:
            for existing in excel.Workbooks:
                try:
                    if Path(str(existing.FullName)).resolve() == path.resolve():
                        workbook = existing
                        break
                except Exception:
                    continue
        except Exception:
            workbook = None

        if workbook is None:
            workbook = excel.Workbooks.Open(str(path))

        try:
            workbook.Activate()
        except Exception:
            pass

        try:
            excel.Visible = True
            excel.WindowState = XL_MAXIMIZED
            excel.ActiveWindow.WindowState = XL_MAXIMIZED
        except Exception:
            pass

        return excel, workbook

    def _get_or_create_sheet_com(self, workbook, sheet_name: str):
        target = (sheet_name or "").strip() or "Sheet1"
        try:
            return workbook.Worksheets(target)
        except Exception:
            sheet = workbook.Worksheets.Add()
            sheet.Name = target
            return sheet

    def _save_and_focus_com(self, excel, workbook) -> None:
        workbook.Save()
        try:
            workbook.Activate()
            excel.Visible = True
            excel.WindowState = XL_MAXIMIZED
            excel.ActiveWindow.WindowState = XL_MAXIMIZED
        except Exception:
            pass

    def list_workbooks(self) -> List[Path]:
        return sorted(self.base_dir.rglob("*.xlsx"), key=lambda p: p.name.lower())

    def find_workbook_matches(self, workbook_ref: Optional[str], limit: int = 5) -> List[Dict[str, str]]:
        raw = (workbook_ref or "").strip()
        if not raw:
            return []

        target = Path(raw).stem.lower()
        scored = []
        for path in self.list_workbooks():
            name = path.stem.lower()
            score = SequenceMatcher(None, target, name).ratio()
            if target in name:
                score += 0.35
            if name.startswith(target):
                score += 0.1
            if score >= 0.45:
                scored.append((score, path))

        scored.sort(key=lambda item: (-item[0], item[1].name.lower()))
        matches = []
        for _, path in scored[:limit]:
            relative = path.relative_to(self.base_dir)
            matches.append(
                {
                    "name": path.name,
                    "stem": path.stem,
                    "path": str(path),
                    "relative_path": str(relative),
                }
            )
        return matches

    def read_range(self, workbook_ref: Optional[str], sheet_name: str, range_name: str) -> List[List[str]]:
        path = self.ensure_workbook(workbook_ref)
        wb = load_workbook(path, data_only=True)
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{sheet_name}' does not exist in {path.name}.")
        ws = wb[sheet_name]
        cells = ws[range_name]
        if not isinstance(cells, tuple):
            cells = ((cells,),)
        rows = []
        for row in cells:
            rows.append(["" if cell.value is None else str(cell.value) for cell in row])
        return rows

    def read_cell_by_position(
        self,
        workbook_ref: Optional[str],
        sheet_name: str,
        row_number: int,
        column_number: int,
    ) -> str:
        if row_number <= 0 or column_number <= 0:
            raise ValueError("Row and column numbers must be positive.")
        path = self.ensure_workbook(workbook_ref)
        wb = load_workbook(path, data_only=True)
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{sheet_name}' does not exist in {path.name}.")
        ws = wb[sheet_name]
        value = ws.cell(row=row_number, column=column_number).value
        return "" if value is None else str(value)

    def append_row(self, workbook_ref: Optional[str], sheet_name: str, values: List[str]) -> str:
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            last_row = ws.Cells(ws.Rows.Count, 1).End(XL_UP).Row
            if last_row == 1 and ws.Cells(1, 1).Value in (None, ""):
                target_row = 1
            else:
                target_row = last_row + 1
            for col_idx, value in enumerate(values, start=1):
                ws.Cells(target_row, col_idx).Value = value
            self._save_and_focus_com(excel, workbook)
            return path.name
        except Exception:
            wb = load_workbook(path)
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.create_sheet(sheet_name)
            ws.append(values)
            wb.save(path)
        return path.name

    def update_range(
        self,
        workbook_ref: Optional[str],
        sheet_name: str,
        range_name: str,
        values: List[List[str]],
    ) -> str:
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            target = ws.Range(range_name)
            if len(values) == 1 and len(values[0]) == 1:
                target.Value = values[0][0]
            else:
                target.Value = values
            self._save_and_focus_com(excel, workbook)
            return path.name
        except Exception:
            wb = load_workbook(path)
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.create_sheet(sheet_name)
            cells = ws[range_name]
            if not isinstance(cells, tuple):
                cells = ((cells,),)
            for r_idx, row in enumerate(cells):
                for c_idx, cell in enumerate(row):
                    try:
                        cell.value = values[r_idx][c_idx]
                    except IndexError:
                        cell.value = None
            wb.save(path)
        return path.name

    def create_sheet(self, workbook_ref: Optional[str], sheet_name: str) -> str:
        clean_sheet = (sheet_name or "").strip()
        if not clean_sheet:
            raise ValueError("Sheet name is required.")
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            self._get_or_create_sheet_com(workbook, clean_sheet)
            self._save_and_focus_com(excel, workbook)
            return path.name
        except Exception:
            wb = load_workbook(path)
            if clean_sheet not in wb.sheetnames:
                ws = wb.create_sheet(clean_sheet)
                if len(wb.sheetnames) == 2 and wb.sheetnames[0] == "Sheet" and ws.max_row == 1 and ws.max_column == 1:
                    default_ws = wb["Sheet"]
                    if default_ws["A1"].value in (None, ""):
                        wb.remove(default_ws)
            wb.save(path)
        return path.name

    def apply_column_formula(
        self,
        workbook_ref: Optional[str],
        sheet_name: str,
        column_ref: Union[int, str],
        formula_name: str,
    ) -> str:
        path = self.ensure_workbook(workbook_ref)
        if isinstance(column_ref, int):
            column_index = column_ref
        else:
            raw = str(column_ref).strip()
            column_index = int(raw) if raw.isdigit() else column_index_from_string(raw.upper())

        if column_index <= 0:
            raise ValueError("Column index must be positive.")

        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            last_data_row = ws.Cells(ws.Rows.Count, column_index).End(XL_UP).Row
            if last_data_row == 1 and ws.Cells(1, column_index).Value in (None, ""):
                raise ValueError("That column is empty, so I cannot apply a formula yet.")
            start_row = 2 if last_data_row >= 2 else 1
            formula_row = last_data_row + 1
            letter = get_column_letter(column_index)
            fn = "AVERAGE" if formula_name.lower() == "average" else "SUM"
            target_cell = f"{letter}{formula_row}"
            ws.Range(target_cell).Formula = f"={fn}({letter}{start_row}:{letter}{last_data_row})"
            self._save_and_focus_com(excel, workbook)
            return target_cell
        except Exception:
            wb = load_workbook(path)
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.create_sheet(sheet_name)
            last_data_row = 0
            for row in range(ws.max_row, 0, -1):
                value = ws.cell(row=row, column=column_index).value
                if value not in (None, ""):
                    last_data_row = row
                    break
            if last_data_row == 0:
                raise ValueError("That column is empty, so I cannot apply a formula yet.")
            start_row = 2 if last_data_row >= 2 else 1
            formula_row = last_data_row + 1
            letter = get_column_letter(column_index)
            fn = "AVERAGE" if formula_name.lower() == "average" else "SUM"
            formula = f"={fn}({letter}{start_row}:{letter}{last_data_row})"
            target_cell = f"{letter}{formula_row}"
            ws[target_cell] = formula
            wb.save(path)
        return target_cell

    def update_cell_where(
        self,
        workbook_ref: Optional[str],
        sheet_name: str,
        lookup_column: str,
        lookup_value: str,
        target_column: str,
        target_value: str,
    ) -> str:
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            used_columns = max(1, ws.UsedRange.Columns.Count)
            used_rows = max(1, ws.UsedRange.Rows.Count)
            header_map: Dict[str, int] = {}
            for col_idx in range(1, used_columns + 1):
                header = ws.Cells(1, col_idx).Value
                if header is None:
                    continue
                header_map[str(header).strip().lower()] = col_idx
            lookup_index = header_map.get(lookup_column.strip().lower())
            target_index = header_map.get(target_column.strip().lower())
            if not lookup_index:
                raise ValueError(f"I couldn't find a '{lookup_column}' column in {sheet_name}.")
            if not target_index:
                raise ValueError(f"I couldn't find a '{target_column}' column in {sheet_name}.")
            normalized_lookup = lookup_value.strip().lower()
            for row_idx in range(2, used_rows + 1):
                current = ws.Cells(row_idx, lookup_index).Value
                if current is None:
                    continue
                if str(current).strip().lower() == normalized_lookup:
                    ws.Cells(row_idx, target_index).Value = target_value
                    self._save_and_focus_com(excel, workbook)
                    return f"{get_column_letter(target_index)}{row_idx}"
            raise ValueError(f"I couldn't find a row where {lookup_column} is {lookup_value}.")
        except Exception:
            wb = load_workbook(path)
            if sheet_name not in wb.sheetnames:
                raise ValueError(f"Sheet '{sheet_name}' does not exist in {path.name}.")
            ws = wb[sheet_name]
            if ws.max_row < 1:
                raise ValueError(f"Sheet '{sheet_name}' is empty.")
            header_map: Dict[str, int] = {}
            for col_idx in range(1, ws.max_column + 1):
                header = ws.cell(row=1, column=col_idx).value
                if header is None:
                    continue
                header_map[str(header).strip().lower()] = col_idx
            lookup_index = header_map.get(lookup_column.strip().lower())
            target_index = header_map.get(target_column.strip().lower())
            if not lookup_index:
                raise ValueError(f"I couldn't find a '{lookup_column}' column in {sheet_name}.")
            if not target_index:
                raise ValueError(f"I couldn't find a '{target_column}' column in {sheet_name}.")
            normalized_lookup = lookup_value.strip().lower()
            for row_idx in range(2, ws.max_row + 1):
                current = ws.cell(row=row_idx, column=lookup_index).value
                if current is None:
                    continue
                current_text = str(current).strip().lower()
                if current_text == normalized_lookup:
                    ws.cell(row=row_idx, column=target_index).value = target_value
                    wb.save(path)
                    return f"{get_column_letter(target_index)}{row_idx}"
            raise ValueError(f"I couldn't find a row where {lookup_column} is {lookup_value}.")

    def highlight_row(
        self,
        workbook_ref: Optional[str],
        sheet_name: str,
        row_number: int,
        fill_color: str = "FFF59D",
    ) -> str:
        if row_number <= 0:
            raise ValueError("Row number must be positive.")
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            last_col = ws.Cells(row_number, ws.Columns.Count).End(XL_TO_LEFT).Column
            if last_col <= 1 and ws.Cells(row_number, 1).Value in (None, ""):
                last_col = max(1, ws.UsedRange.Columns.Count)
            end_letter = get_column_letter(max(1, int(last_col)))
            ws.Range(f"A{row_number}:{end_letter}{row_number}").Interior.ColorIndex = 36
            self._save_and_focus_com(excel, workbook)
            return path.name
        except Exception:
            wb = load_workbook(path)
            if sheet_name not in wb.sheetnames:
                raise ValueError(f"Sheet '{sheet_name}' does not exist in {path.name}.")
            ws = wb[sheet_name]
            fill = PatternFill(fill_type="solid", fgColor=fill_color)
            max_columns = max(1, ws.max_column)
            for column_index in range(1, max_columns + 1):
                ws.cell(row=row_number, column=column_index).fill = fill
            wb.save(path)
        return path.name

    def set_row_values(self, workbook_ref: Optional[str], sheet_name: str, row_number: int, values: List[str]) -> str:
        if row_number <= 0:
            raise ValueError("Row number must be positive.")
        path = self.ensure_workbook(workbook_ref)
        try:
            excel, workbook = self._open_workbook_com(path)
            ws = self._get_or_create_sheet_com(workbook, sheet_name)
            for col_idx, value in enumerate(values, start=1):
                ws.Cells(row_number, col_idx).Value = value
            self._save_and_focus_com(excel, workbook)
            return path.name
        except Exception:
            wb = load_workbook(path)
            ws = wb[sheet_name] if sheet_name in wb.sheetnames else wb.create_sheet(sheet_name)
            for col_idx, value in enumerate(values, start=1):
                ws.cell(row=row_number, column=col_idx).value = value
            wb.save(path)
            return path.name

    def open_workbook(
        self,
        workbook_ref: Optional[str],
        sheet_name: Optional[str] = None,
        create_if_missing: bool = True,
    ) -> bool:
        path = self.ensure_workbook(workbook_ref) if create_if_missing else self.resolve_existing_workbook_path(workbook_ref)
        if not path or not path.exists():
            return False
        return self.open_workbook_path(path, sheet_name)

    def open_workbook_path(self, path: Path, sheet_name: Optional[str] = None) -> bool:
        try:
            import win32com.client  # type: ignore

            excel = win32com.client.Dispatch("Excel.Application")
            excel.Visible = True
            try:
                excel.WindowState = XL_MAXIMIZED
            except Exception:
                pass
            workbook = excel.Workbooks.Open(str(path))
            try:
                workbook.Activate()
            except Exception:
                pass
            if sheet_name:
                try:
                    workbook.Worksheets(sheet_name).Activate()
                except Exception:
                    pass
            try:
                excel.Visible = True
                excel.WindowState = XL_MAXIMIZED
                excel.ActiveWindow.WindowState = XL_MAXIMIZED
            except Exception:
                pass
            return True
        except Exception as e:
            logger.warning("[EXCEL] COM open failed, falling back to startfile: %s", e)
            try:
                os.startfile(str(path))
                return True
            except Exception as e2:
                logger.warning("[EXCEL] Failed to open workbook: %s", e2)
                return False

