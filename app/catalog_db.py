"""SQLite fitment catalog, model aliases and a simulated inventory lookup."""
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


def _char_trigrams(text: str) -> set[str]:
    s = f"  {text.lower().strip()}  "
    if len(s) < 3:
        return {s}
    return {s[i : i + 3] for i in range(len(s) - 2)}


def _trigram_jaccard(a: str, b: str) -> float:
    ta, tb = _char_trigrams(a), _char_trigrams(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class ERPClient:
    """Mockable ERP/POS price & inventory tool with fail-closed offline default."""

    def __init__(self, live_enabled: bool = False, mock_inventory: Optional[Dict[str, Dict[str, Any]]] = None):
        self.live_enabled = live_enabled
        self.mock_inventory = mock_inventory if mock_inventory is not None else {
            "OIL-0W20-SYN-4L": {"price_thb": 1450, "stock_qty": 18},
            "OIL-5W30-DSL-6L": {"price_thb": 1890, "stock_qty": 12},
            "R1": {"price_thb": 890, "stock_qty": 9},
        }

    def get_price_stock(self, sku: str) -> Dict[str, Any]:
        if not self.live_enabled:
            return {"available": False, "reason": "erp_offline"}
        item = self.mock_inventory.get(sku.upper())
        if not item:
            return {"available": False, "reason": "sku_not_in_erp"}
        return {"available": True, "sku": sku.upper(), **item}


class ThaiAutoCatalogDB:
    """SQLite-backed Thai automotive fitment catalog with Hybrid Alias Resolution."""

    def __init__(self, db_path: Path, seed_path: Optional[Path] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        if seed_path and self.count_fitment() == 0:
            self.load_seed(Path(seed_path))

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                sku TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                viscosity TEXT,
                api_spec TEXT,
                pack_l REAL
            );
            CREATE TABLE IF NOT EXISTS fitment_rules (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                make TEXT NOT NULL,
                model TEXT NOT NULL,
                year_from INTEGER NOT NULL,
                year_to INTEGER NOT NULL,
                engine_l TEXT NOT NULL,
                fuel_type TEXT NOT NULL,
                capacity_l REAL,
                sku TEXT NOT NULL REFERENCES products(sku),
                pack_recommendation TEXT
            );
            CREATE TABLE IF NOT EXISTS vehicle_aliases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                alias TEXT NOT NULL,
                canonical_model TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    def load_seed(self, seed_path: Path) -> None:
        data = json.loads(seed_path.read_text(encoding="utf-8"))
        for p in data["products"]:
            self.conn.execute(
                "INSERT OR REPLACE INTO products (sku, name, viscosity, api_spec, pack_l) VALUES (?, ?, ?, ?, ?)",
                (p["sku"], p["name"], p.get("viscosity"), p.get("api_spec"), p.get("pack_l")),
            )
        seen_aliases = set()
        for f in data["fitment"]:
            self.conn.execute(
                """INSERT INTO fitment_rules
                   (make, model, year_from, year_to, engine_l, fuel_type, capacity_l, sku, pack_recommendation)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    f["make"],
                    f["model"],
                    int(f["year_from"]),
                    int(f["year_to"]),
                    str(f["engine_l"]),
                    f["fuel_type"],
                    float(f.get("capacity_l", 4.0)),
                    f["sku"],
                    f.get("pack_recommendation", ""),
                ),
            )
            for alias in [f["model"], f"{f['make']} {f['model']}"] + f.get("aliases", []):
                key = (alias.lower(), f["model"])
                if key not in seen_aliases:
                    seen_aliases.add(key)
                    self.conn.execute(
                        "INSERT INTO vehicle_aliases (alias, canonical_model) VALUES (?, ?)",
                        (alias, f["model"]),
                    )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def count_fitment(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM fitment_rules").fetchone()
        return int(row[0])

    def list_products(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute("SELECT sku, name, viscosity, api_spec, pack_l FROM products").fetchall()
        return [dict(r) for r in rows]

    def list_fitment_rows(self) -> List[Dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT make, model, year_from, year_to, engine_l, fuel_type, capacity_l, sku, pack_recommendation FROM fitment_rules"
        ).fetchall()
        return [dict(r) for r in rows]

    def known_families_and_models(self) -> tuple[List[str], List[str], List[str]]:
        makes = sorted({r[0] for r in self.conn.execute("SELECT DISTINCT make FROM fitment_rules").fetchall()})
        models = sorted({r[0] for r in self.conn.execute("SELECT DISTINCT model FROM fitment_rules").fetchall()})
        skus = sorted({r[0] for r in self.conn.execute("SELECT DISTINCT sku FROM products").fetchall()})
        return makes, models, skus

    def is_brand_only(self, query: str) -> Optional[str]:
        """Return canonical make name if query is solely a vehicle brand (e.g., 'Toyota')."""
        q = query.strip().lower()
        if not q:
            return None
        makes = self.conn.execute("SELECT DISTINCT make FROM fitment_rules").fetchall()
        for row in makes:
            if row[0].lower() == q:
                return row[0]
        return None

    def resolve_model_alias(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """Rank suggestions by exact match, substring overlap and trigram Jaccard similarity."""
        q = query.strip().lower()
        if not q or self.is_brand_only(q):
            return []
        aliases = self.conn.execute("SELECT alias, canonical_model FROM vehicle_aliases").fetchall()
        best_by_model: Dict[str, float] = {}
        for row in aliases:
            alias_l = row["alias"].lower()
            model = row["canonical_model"]
            if q == alias_l:
                score = 1.0
            elif alias_l in q or q in alias_l:
                score = 0.82 + 0.15 * (min(len(q), len(alias_l)) / max(len(q), len(alias_l)))
            else:
                score = _trigram_jaccard(q, alias_l)
            if score > best_by_model.get(model, 0.0):
                best_by_model[model] = round(score, 4)

        ranked = sorted(best_by_model.items(), key=lambda kv: kv[1], reverse=True)
        return [{"model": m, "score": s} for m, s in ranked[:top_k] if s >= 0.25]

    def exact_model_alias(self, query: str) -> Optional[str]:
        """Return a catalog model only when the supplied alias identifies exactly one."""
        rows = self.conn.execute(
            "SELECT DISTINCT canonical_model FROM vehicle_aliases WHERE alias = ? COLLATE NOCASE",
            (query.strip(),),
        ).fetchall()
        return rows[0][0] if len(rows) == 1 else None
