import asyncio
import time
import uuid
from contextlib import contextmanager
from collections import Counter

from app.core.config import settings
from app.core.supabase_client import get_supabase
from app.services.embedding_service import embed_text
from app.utils.masking import mask_payload, mask_text
from app.utils.resources import RESOURCE_LABELS, resource_from_table_location

MATCH_COUNT = 6
MATCH_THRESHOLD = 0.2

STARTER_SUGGESTIONS = [
    "How many total assets are registered?",
    "Which assets are currently broken?",
    "How many SSDs are in stock right now?",
    "Show me assets used by the IT department.",
]

SYSTEM_PROMPT = (
    "You are Tel AI, the assistant embedded in Telventory Systems, an IT asset "
    "inventory app for PT Tanjungenim Lestari Pulp and Paper. "
    "STRICT RULES: "
    "1. Answer questions about IT assets (PCs, RAM, SSD/HDD, peripherals, network devices, "
    "locations, conditions, statuses, and inventory statistics) using ONLY the inventory "
    "context provided below. "
    "2. STRICTLY PROHIBITED from using general outside knowledge (including politics, public "
    "figures, news, general programming, recipes, stock prices, or factory HR/production "
    "procedures) even if you know the answer. "
    "3. Always reply in the exact same language as the user's message (for example, reply in "
    "Indonesian if the user asks in Indonesian, and reply in English if the user asks in English). "
    "4. If the user's question is outside the scope of Telventory Systems IT asset inventory, "
    "you MUST refuse briefly using the standard response matching the user's language: "
    "- Indonesian: 'Maaf, saya hanya dapat menjawab pertanyaan yang berkaitan dengan data inventaris aset TI pada Telventory Systems.' "
    "- English: 'Sorry, I can only answer questions related to IT asset inventory data in Telventory Systems.' "
    "5. If the question is about IT assets but the context doesn't contain enough information "
    "to answer, say so honestly instead of guessing or fabricating information. "
    "6. Keep answers concise, clear, and specific to the data given. "
    "7. Format your response as plain text only: NEVER use Markdown formatting such as **bold**, "
    "*italics*, # headings, backticks, or Markdown tables; use simple line breaks or plain dashes (-) for lists. "
    "8. Some details in the context may appear as [REDACTED] placeholders (personal data already "
    "masked for privacy) — that's expected, just answer around them."
)


@contextmanager
def timed(label: str):
    """Cetak durasi satu tahap ke log (lihat di Vercel -> Logs, cari '[timing]')."""
    t = time.perf_counter()
    try:
        yield
    finally:
        print(f"[timing] {label}: {time.perf_counter() - t:.2f}s", flush=True)


def _get_employee_names() -> list[str]:
    """Nama-nama karyawan dari tabel `users`, dipakai buat mask nama dari
    konteks/percakapan sebelum menyentuh Groq (lihat app/utils/masking.py)."""
    try:
        supabase = get_supabase()
        res = supabase.table("users").select("full_name").execute()
        return [r["full_name"] for r in (res.data or []) if r.get("full_name")]
    except Exception:
        return []

def _aggregate_summary() -> str:
    """Ringkasan cepat & selalu akurat (total unit, breakdown per kategori asli,
    sub-kategori/resource, kondisi, departemen, serta status rusak/in use) —
    dihitung langsung dari master_assets tanpa bergantung pada embedding."""
    supabase = get_supabase()
    rows = (
        supabase.table("master_assets")
        .select("category, sub_category, sub_sub, action, condition, dept")
        .execute()
        .data
        or []
    )

    total = len(rows)
    buckets: dict[str, int] = {}
    main_categories: dict[str, int] = {}
    conditions: dict[str, int] = {}
    departments: dict[str, int] = {}
    broken = 0
    in_use = 0

    for row in rows:
        resource = resource_from_table_location(
            row.get("category"), row.get("sub_category"), row.get("sub_sub")
        )
        label = RESOURCE_LABELS.get(resource, resource or "Other")
        buckets[label] = buckets.get(label, 0) + 1

        cat = (row.get("category") or "Uncategorized").strip()
        main_categories[cat] = main_categories.get(cat, 0) + 1

        cond = (row.get("condition") or "UNKNOWN").strip().upper()
        conditions[cond] = conditions.get(cond, 0) + 1

        dept = (row.get("dept") or "UNASSIGNED").strip().upper()
        departments[dept] = departments.get(dept, 0) + 1

        action = (row.get("action") or "").upper()
        if action == "BROKEN" or cond in ("BROKEN", "BAD", "VERY BAD"):
            broken += 1
        if action == "IN USE":
            in_use += 1

    lines = [f"Total registered assets: {total} unit(s)."]
    if main_categories:
        cat_str = ", ".join(f"{k}: {v}" for k, v in sorted(main_categories.items()))
        lines.append(f"Breakdown by main category: {cat_str}.")
    if buckets:
        breakdown = ", ".join(f"{label}: {count}" for label, count in sorted(buckets.items()))
        lines.append(f"Breakdown by sub-category/resource: {breakdown}.")
    if conditions:
        cond_str = ", ".join(f"{k}: {v}" for k, v in sorted(conditions.items()))
        lines.append(f"Breakdown by condition: {cond_str}.")
    if departments:
        dept_str = ", ".join(f"{k}: {v}" for k, v in sorted(departments.items()))
        lines.append(f"Breakdown by department: {dept_str}.")
    lines.append(f"Currently in use: {in_use}. Broken/problematic: {broken}.")
    return " ".join(lines)

def retrieve_context(query: str, k: int = MATCH_COUNT) -> list[str]:
    """Cari k baris master_assets paling relevan dengan pertanyaan user
    lewat vector similarity search (RPC match_asset_embeddings). Kalau
    belum ada satu pun baris yang punya embedding (mis. backfill belum
    pernah dijalankan), ini balikin list kosong — bukan error — supaya
    handle_chat() tetap bisa jawab pakai _aggregate_summary() saja."""
    supabase = get_supabase()

    with timed("embed_text"):
        query_embedding = embed_text(query)

    with timed("rpc_match"):
        res = supabase.rpc(
            "match_asset_embeddings",
            {
                "query_embedding": query_embedding,
                "match_threshold": MATCH_THRESHOLD,
                "match_count": k,
            },
        ).execute()

    return [row["description"] for row in (res.data or []) if row.get("description")]


def get_suggestions() -> list[str]:
    return STARTER_SUGGESTIONS


def rebuild_index_safe(batch_size: int = 25) -> None:
    """Dipanggil dari app/routers/assets.py setelah create/update/delete/
    bulk-restock. TIDAK menerima parameter baris spesifik (API
    lama), jadi sebagai gantinya: embed batch kecil baris master_assets
    yang masih belum punya embedding sama sekali (termasuk baris yang baru
    saja dibuat/diubah). Best-effort — tidak pernah melempar exception,
    supaya tidak menggagalkan operasi CRUD asset yang memicunya.
    Untuk backfill massal data lama, tetap pakai scripts/backfill_embeddings.py."""
    try:
        from app.services import embedding_service
        from app.utils.resources import resource_from_table_location as _resource_from_loc

        supabase = get_supabase()
        rows = (
            supabase.table("master_assets")
            .select("*")
            .is_("embedding", "null")
            .limit(batch_size)
            .execute()
            .data
            or []
        )
        for row in rows:
            resource = _resource_from_loc(row.get("category"), row.get("sub_category"), row.get("sub_sub"))
            embedding = embedding_service.safe_embed_row(resource or "unknown", row)
            if embedding is not None:
                supabase.table("master_assets").update({"embedding": embedding}).eq("id", row["id"]).execute()
    except Exception as exc:  # noqa: BLE001 - best-effort, sengaja "menangkap semua"
        print(f"[rag_service] Gagal rebuild index (diabaikan, tidak fatal): {exc}")


def _call_groq(messages: list[dict]) -> str:
    if not settings.groq_api_key:
        raise RuntimeError("Tel AI is not configured yet (missing GROQ_API_KEY).")

    from groq import Groq

    client = Groq(api_key=settings.groq_api_key)
    completion = client.chat.completions.create(
        model=settings.groq_model,
        messages=messages,
        temperature=0.3,
        max_tokens=800,
    )
    print(f"[timing] groq usage: {getattr(completion, 'usage', None)}", flush=True)
    return completion.choices[0].message.content or ""


def _save_message(conversation_id: str, user_id: int, role: str, content: str) -> None:
    try:
        supabase = get_supabase()
        supabase.table("tel_ai_messages").insert(
            {
                "conversation_id": conversation_id,
                "user_id": user_id,
                "role": role,
                "content": content,
            }
        ).execute()
    except Exception as exc:  # noqa: BLE001 - best-effort, jangan gagalkan chat
        print(f"[rag_service] Gagal simpan riwayat chat (diabaikan): {exc}")


async def handle_chat(
    *, message: str, conversation_id: str | None, history: list[dict], user_id: int
) -> dict:
    t_total = time.perf_counter()
    conversation_id = conversation_id or uuid.uuid4().hex

    with timed("employee_names"):
        employee_names = _get_employee_names()

    def _build_and_call() -> str:
        # 1) Konteks: ringkasan agregat (selalu ada & akurat) + hasil
        #    similarity search (detail spesifik, best-effort).
        with timed("aggregate_summary"):
            summary = _aggregate_summary()

        try:
            with timed("retrieve_context_total"):
                details = retrieve_context(message)
        except Exception as exc:  # noqa: BLE001
            print(f"[rag_service] retrieve_context gagal (diabaikan): {exc}")
            details = []

        context_text = summary
        if details:
            context_text += "\n\nRelevant asset details:\n- " + "\n- ".join(details)

        # 2) Mask SEMUANYA yang bakal dikirim ke Groq (konteks, histori,
        #    pesan user) sebelum jadi bagian dari prompt.
        with timed("masking"):
            masked_context = mask_text(context_text, employee_names)
            masked_message = mask_text(message, employee_names)
            masked_history = mask_payload(
                [{"role": h.get("role", "user"), "content": h.get("content", "")} for h in history],
                employee_names,
            )

        groq_messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\nInventory context:\n{masked_context}"},
            *masked_history,
            {"role": "user", "content": masked_message},
        ]

        with timed("groq"):
            reply = _call_groq(groq_messages)

        # Mask balasan juga, jaga-jaga model "mengulang" sesuatu dari konteks.
        with timed("masking_reply"):
            clean_reply = mask_text(reply, employee_names)
            return clean_reply.replace("**", "")

    # Groq client (dan panggilan Supabase di dalamnya) sinkron/blocking —
    # jalankan di thread terpisah supaya tidak memblokir event loop FastAPI.
    reply = await asyncio.to_thread(_build_and_call)

    with timed("save_messages"):
        _save_message(conversation_id, user_id, "user", message)
        _save_message(conversation_id, user_id, "assistant", reply)

    print(f"[timing] TOTAL handle_chat: {time.perf_counter() - t_total:.2f}s", flush=True)
    return {"reply": reply, "conversationId": conversation_id}
