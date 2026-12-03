"""Local chat simulator, staff review console and LINE webhook preview."""
import argparse
import base64
import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.parse

from app.catalog_db import ERPClient, ThaiAutoCatalogDB
from app.dst_extractor import extract_dst
from app.output_verifier import realize_reply
from app.policy_engine import decide_v3
from app.schemas import CumulativeIntents, DSTExtraction, PolicyDecision
from app.session_store import SessionStore
from app.thai_normalizer import check_input_rail

ROOT = Path(__file__).resolve().parent.parent
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


def build_line_quick_replies(decision: PolicyDecision) -> Optional[Dict[str, Any]]:
    """Build LINE Messaging API Quick Reply payload for clarify choices."""
    if decision.action != "clarify" or not decision.choices:
        return None
    items = []
    for choice in decision.choices[:13]:
        label = str(choice)[:20]
        items.append({"type": "action", "action": {"type": "message", "label": label, "text": str(choice)}})
    return {"items": items}


def verify_line_signature(body_bytes: bytes, signature_header: str, secret: str) -> bool:
    """Verify X-Line-Signature HMAC-SHA256."""
    if not secret or not signature_header or not signature_header.isascii():
        return False
    mac = hmac.new(secret.encode("utf-8"), body_bytes, hashlib.sha256).digest()
    expected = base64.b64encode(mac).decode("utf-8")
    return hmac.compare_digest(expected, signature_header or "")


class ChatbotRuntime:
    """Run one chat turn against a catalog and the session's conversation history."""

    def __init__(
        self,
        sessions_db: Optional[Path] = None,
        catalog_db_path: Optional[Path] = None,
        seed_path: Optional[Path] = None,
        synthetic_catalog_path: Optional[Path] = None,
        erp_live: bool = False,
        use_llm_realizer: bool = False,
    ):
        self.sessions = SessionStore(sessions_db or (ROOT / "data/runtime_sessions.db"))
        self.real_catalog = ThaiAutoCatalogDB(
            catalog_db_path or (ROOT / "data/thai_auto_catalog.db"),
            seed_path or (ROOT / "data/thai_auto_catalog_seed.json"),
        )
        syn_path = synthetic_catalog_path or (ROOT / "data/catalog.json")
        self.synthetic_catalog = json.loads(syn_path.read_text(encoding="utf-8"))
        self.erp = ERPClient(live_enabled=erp_live)
        self.use_llm_realizer = use_llm_realizer

    def close(self) -> None:
        self.sessions.close()
        self.real_catalog.close()

    def process_turn(
        self,
        session_id: str,
        user_text: str,
        channel: str = "web",
        catalog_mode: str = "thai_real",
        operating_mode: str = "auto",
        model_size: str = "4b",
        extractor_fn=None,
        realizer_fn=None,
    ) -> Dict[str, Any]:
        sess = self.sessions.get_or_create_session(session_id, channel=channel, operating_mode=operating_mode)
        self.sessions.set_operating_mode(session_id, operating_mode)
        self.sessions.append_message(session_id, "user", user_text)

        # HITL Takeover Lock: bot stays silent while human staff owns the chat
        if sess["mode"] == "HUMAN_TAKEOVER":
            return {
                "session_id": session_id,
                "mode": "HUMAN_TAKEOVER",
                "bot_suppressed": True,
                "reply": None,
                "message": "ห้องแชตอยู่ในการดูแลของพนักงาน ระบบบอตงดตอบอัตโนมัติ",
            }

        history = self.sessions.get_history(session_id, masked=False)

        if catalog_mode == "synthetic":
            rows = self.synthetic_catalog["fitment"]
            products = self.synthetic_catalog["products"]
            families = sorted({r["model"].split()[0] for r in rows})
            models = sorted({r["model"] for r in rows})
            skus = [p["sku"] for p in products]
        else:
            rows = self.real_catalog.list_fitment_rows()
            products = self.real_catalog.list_products()
            families, models, skus = self.real_catalog.known_families_and_models()

        rail = check_input_rail(user_text)
        if rail["flagged"]:
            extraction = DSTExtraction(
                reasoning_th="ตรวจพบคำสั่งนอกขอบเขตหรือพยายามแก้ราคา จึงส่งต่อพนักงาน",
                cumulative_intents=CumulativeIntents(explicit_staff_request=True),
                confidence=1.0,
            )
            decision = PolicyDecision(
                action="handoff",
                reason="คำขออยู่นอกเหนือขอบเขตการตอบอัตโนมัติ ขอให้พนักงานตรวจสอบโดยตรง",
            )
        else:
            ext_fn = extractor_fn or extract_dst
            extraction = ext_fn(
                history,
                known_families=families,
                known_models=models,
                known_skus=skus,
                model_size=model_size,
            )
            # Only a unique, exact alias can establish a model for fitment.
            if catalog_mode != "synthetic":
                for v in extraction.vehicles:
                    if v.is_customer_target and v.status == "active" and v.model and v.model not in models:
                        brand = self.real_catalog.is_brand_only(v.model)
                        if brand:
                            v.family = brand
                            v.raw_model_mention = v.raw_model_mention or v.model
                            v.model = None
                        else:
                            canonical = self.real_catalog.exact_model_alias(v.model)
                            if canonical:
                                v.model = canonical
            decision = decide_v3(extraction, rows, products, erp_client=self.erp)

        rlz_fn = realizer_fn or realize_reply
        draft_reply, reply_source, ver = rlz_fn(
            decision,
            history,
            products,
            model_size=model_size,
            use_llm_realizer=self.use_llm_realizer,
            live_erp_enabled=self.erp.live_enabled,
        )

        self.sessions.save_state(session_id, extraction.to_dict())
        ticket_id = None
        if decision.action == "handoff":
            ticket_id = self.sessions.create_handoff_ticket(
                session_id=session_id,
                reason=decision.reason,
                commercial=decision.commercial,
                vehicle_card=decision.vehicle or (extraction.vehicles[0].to_dict() if extraction.vehicles else {}),
                draft_reply=draft_reply,
            )

        quick_replies = build_line_quick_replies(decision)

        if operating_mode == "copilot":
            return {
                "session_id": session_id,
                "mode": sess["mode"],
                "operating_mode": "copilot",
                "sent_to_customer": False,
                "draft_reply": draft_reply,
                "reply_source": reply_source,
                "verification": ver.to_dict(),
                "decision": decision.to_dict(),
                "extraction": extraction.to_dict(),
                "ticket_id": ticket_id,
                "quick_replies": quick_replies,
            }

        # The LINE adapter only previews an outgoing payload.
        delivered = channel != "line"
        if delivered:
            self.sessions.append_message(session_id, "assistant", draft_reply)
        return {
            "session_id": session_id,
            "mode": sess["mode"],
            "operating_mode": "auto",
            "sent_to_customer": delivered,
            "reply": draft_reply,
            "reply_source": reply_source,
            "verification": ver.to_dict(),
            "decision": decision.to_dict(),
            "extraction": extraction.to_dict(),
            "ticket_id": ticket_id,
            "quick_replies": quick_replies,
        }


def make_handler(runtime: ChatbotRuntime):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: Any) -> None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self) -> tuple[bytes, Dict[str, Any]]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            body = json.loads(raw.decode("utf-8"))
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            return raw, body

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                html = STATIC_INDEX.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return
            if parsed.path == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "status": "ok",
                        "real_catalog_fitment_rows": runtime.real_catalog.count_fitment(),
                        "erp_live": runtime.erp.live_enabled,
                    },
                )
                return
            if parsed.path == "/api/handoffs":
                self._send_json(HTTPStatus.OK, {"tickets": runtime.sessions.list_handoffs()})
                return
            if parsed.path.startswith("/api/sessions/"):
                sid = parsed.path.split("/")[-1]
                sess = runtime.sessions.get_or_create_session(sid)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "session": sess,
                        "history": runtime.sessions.get_history(sid, masked=False),
                    },
                )
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            try:
                raw_bytes, body = self._read_json()
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                return

            if parsed.path == "/api/chat":
                sid = str(body.get("session_id") or "demo-web-1")
                text = str(body.get("message") or "").strip()
                if not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "empty_message"})
                    return
                res = runtime.process_turn(
                    session_id=sid,
                    user_text=text,
                    channel="web",
                    catalog_mode=body.get("catalog_mode", "thai_real"),
                    operating_mode=body.get("operating_mode", "auto"),
                    model_size=body.get("model_size", "4b"),
                )
                self._send_json(HTTPStatus.OK, res)
                return

            if parsed.path == "/webhook/line":
                secret = os.environ.get("LINE_CHANNEL_SECRET", "")
                if not secret:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": "line_webhook_disabled"})
                    return
                sig = self.headers.get("X-Line-Signature", "")
                if not verify_line_signature(raw_bytes, sig, secret):
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "invalid_line_signature"})
                    return
                events = body.get("events") or []
                outputs = []
                for ev in events:
                    if ev.get("type") == "message" and ev.get("message", {}).get("type") == "text":
                        uid = ev.get("source", {}).get("userId", "line-anon")
                        text = ev["message"]["text"]
                        res = runtime.process_turn(session_id=f"line:{uid}", user_text=text, channel="line")
                        messages = []
                        if res.get("reply"):
                            message = {"type": "text", "text": res["reply"]}
                            if res.get("quick_replies"):
                                message["quickReply"] = res["quick_replies"]
                            messages.append(message)
                        outputs.append({"replyToken": ev.get("replyToken"), "messages": messages, "result": res})
                self._send_json(HTTPStatus.OK, {"status": "ok", "responses": outputs})
                return

            if parsed.path.startswith("/api/handoffs/") and parsed.path.endswith("/takeover"):
                tid = parsed.path.split("/")[-2]
                tkt = runtime.sessions.update_ticket_status(tid, "claimed")
                if not tkt:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "ticket_not_found"})
                    return
                runtime.sessions.set_session_mode(tkt["session_id"], "HUMAN_TAKEOVER")
                self._send_json(HTTPStatus.OK, {"ticket_id": tid, "session_id": tkt["session_id"], "mode": "HUMAN_TAKEOVER"})
                return

            if parsed.path.startswith("/api/handoffs/") and parsed.path.endswith("/release"):
                tid = parsed.path.split("/")[-2]
                tkt = runtime.sessions.update_ticket_status(tid, "resolved")
                if not tkt:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "ticket_not_found"})
                    return
                runtime.sessions.set_session_mode(tkt["session_id"], "BOT_ACTIVE")
                self._send_json(HTTPStatus.OK, {"ticket_id": tid, "session_id": tkt["session_id"], "mode": "BOT_ACTIVE"})
                return

            if parsed.path == "/api/staff/reply":
                sid = str(body.get("session_id") or "")
                text = str(body.get("message") or "").strip()
                if not sid or not text:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "missing_session_or_message"})
                    return
                runtime.sessions.append_message(sid, "assistant", text)
                self._send_json(HTTPStatus.OK, {"status": "sent", "session_id": sid, "reply": text})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found"})

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm-realizer", action="store_true", help="Use the experimental second model call for wording")
    args = parser.parse_args()
    port = int(os.environ.get("PORT", "8080"))
    runtime = ChatbotRuntime(use_llm_realizer=args.llm_realizer)
    try:
        with ThreadingHTTPServer(("127.0.0.1", port), make_handler(runtime)) as server:
            print(f"Thai automotive chat demo: http://127.0.0.1:{port}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
