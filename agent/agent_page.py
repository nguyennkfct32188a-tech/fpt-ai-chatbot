"""Trang Research Agent của bản trên mạng, dùng được trên điện thoại.

Báo cáo chỉ nằm trong bộ nhớ tạm của máy chủ, không lưu xuống ổ đĩa. Ai có mã trong link mới xem được.
"""

import re
import uuid
from datetime import datetime

import config
import jobs
import pipeline
import streamlit as st
from document_processor import clean
from schemas import CRITERIA
from security import hide_private_data

MAX_CHARS = 50_000  # ngắn hơn bản trên máy, vì mọi người dùng chung lượt Gemini miễn phí
MAX_PHOTOS = 5
MODES = {"full": "Nghiên cứu đầy đủ", "summary": "Tóm tắt nhanh", "concepts": "Khái niệm chính"}
VERDICT_COLORS = {"supported": "green", "partial": "orange", "contradicted": "red", "unverified": "gray"}


def show(api_key, file_types, read_attachments, read_photo):
    """read_attachments(files) -> (các ảnh, các tài liệu), read_photo(ảnh) -> chữ trong ảnh."""
    config.API_KEY = api_key
    st.title("FPT AI Research Agent")
    job = jobs.get(st.query_params.get("job", ""))
    if job is None:
        if "job" in st.query_params:
            st.info("Báo cáo cũ không còn nữa, bạn hãy phân tích lại nhé.")
            del st.query_params["job"]
        show_form(file_types, read_attachments, read_photo)
    elif job["status"] == "running":
        show_progress(job["id"])
    else:
        if job["status"] == "failed":
            st.error(job["error"])
        else:
            show_report(job["result"])
        if st.button("Phân tích bài khác", width="stretch"):
            del st.query_params["job"]
            if job["status"] == "completed":  # bị lỗi thì giữ bài đã dán để thử lại
                st.session_state["agent_text"] = ""
            st.rerun()


# ---- Nhập bài ----
def show_form(file_types, read_attachments, read_photo):
    st.write("Đưa bài học vào, AI sẽ phân tích và chỉ ra kết luận nào có bằng chứng trong bài.")
    with st.form("agent_form"):
        # persist_state: bị lỗi thì bài đã dán vẫn còn
        text = st.text_area(
            "Dán nội dung bài học",
            key="agent_text",
            height=200,
            max_chars=config.MAX_CONTENT_CHARS,
            persist_state="session",
        )
        files = st.file_uploader(
            "Hoặc chụp ảnh bài, chọn file", type=file_types, accept_multiple_files=True, key="agent_files"
        )
        mode = st.radio("Bạn muốn AI làm gì?", list(MODES), format_func=MODES.get, key="agent_mode")
        submitted = st.form_submit_button("Bắt đầu", type="primary", width="stretch")
    if not submitted:
        return

    images, documents = read_attachments(files)
    if len(images) > MAX_PHOTOS:
        st.warning(f"Mỗi lần chỉ đọc được {MAX_PHOTOS} ảnh, hãy bỏ bớt ảnh.")
        return
    parts = [text]
    for number, image in enumerate(images, start=1):
        with st.spinner(f"Đang đọc ảnh {number}/{len(images)}..."):
            parts.append(read_photo(image))
    content = hide_private_data(clean("\n\n".join([*parts, *documents.values()])))
    if len(content) < config.MIN_CONTENT_CHARS:
        st.warning("Bài quá ngắn hoặc không đọc được chữ. Hãy dán thêm nội dung.")
        return

    title = hide_private_data(next(iter(documents), "")) or content.splitlines()[0].lstrip("# ")[:80]
    try:
        job = jobs.submit("research", lambda report: research(title, content, mode, report))
    except jobs.QueueFull:
        st.error("Đang có nhiều người dùng Agent. Hãy thử lại sau vài phút.")
        return
    st.query_params["job"] = job["id"]
    st.rerun()


def research(title, content, mode, report):
    """Chạy ở phía sau, nên tắt màn hình điện thoại vẫn không bị ngắt."""
    result, model, evaluation = pipeline.study(content[:MAX_CHARS], mode, report)
    if len(content) > MAX_CHARS:
        result["warnings"].append("Bài quá dài nên AI chỉ phân tích 50.000 ký tự đầu.")
    evaluations = {}
    if evaluation:
        overall, scores = evaluation
        evaluations["auto"] = {"overall": overall, "scores": scores}
    return {
        "id": uuid.uuid4().hex,
        "title": title,
        "url": "",
        "created_at": datetime.now(pipeline.VIETNAM_TIME).isoformat(),
        "model": model,
        "result": result,
        "evaluations": evaluations,
    }


@st.fragment(run_every=1)
def show_progress(job_id):
    job = jobs.get(job_id)
    if job is None or job["status"] != "running":
        st.rerun()
    st.progress(job["progress"], job["stage"])
    st.caption("Thường mất chưa tới 1 phút. Bạn cứ để trang này mở.")


# ---- Báo cáo ----
def plain(text):
    """Hiện chữ của tài liệu đúng như nó vốn có, không để nó chèn ảnh, link hay định dạng vào trang."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|~$<>:])", r"\\\1", text)


def bullets(items):
    st.markdown("\n".join(f"- {plain(' '.join(item.split()))}" for item in items))


def section(title, items):
    if items:
        st.subheader(title)
        bullets(items)


def show_report(report):
    result = report["result"]
    st.header(plain(result["topic"]))
    for warning in result["warnings"]:
        st.warning(warning)
    evaluation = report["evaluations"].get("auto")
    if evaluation:
        st.metric("Điểm chất lượng (ước lượng)", f"{evaluation['overall']}/100")

    if "summary" in result:
        st.subheader("Tóm tắt")
        st.markdown(plain(result["summary"]))
    section("Ý chính", result.get("key_points"))
    section("Khái niệm chính", result.get("main_concepts"))
    if result.get("conclusions"):
        show_conclusions(result["conclusions"], result["knowledge"])
    if result.get("analysis"):
        st.subheader("Phân tích")
        for point in result["analysis"]:
            st.markdown(f"**{plain(point['question'].strip())}**\n\n{plain(point['finding'])}")
    section("Chỗ bài học tự mâu thuẫn", result.get("contradictions"))
    section("Hạn chế", result.get("limitations"))
    section("Bạn nên kiểm chứng thêm", result.get("to_verify"))

    if result.get("knowledge"):
        with st.expander(f"Kiến thức trích từ bài ({len(result['knowledge'])})"):
            for item in result["knowledge"]:
                st.markdown(plain(item["statement"]))
                show_quote(item)
    if evaluation:
        with st.expander("Điểm từng tiêu chí"):
            for name, label in CRITERIA.items():
                entry = evaluation["scores"][name]
                score = "Chưa chấm được" if entry["score"] is None else f"{entry['score']}/100"
                st.markdown(f"**{label}: {score}** ({entry['method']})\n\n{plain(entry['note'])}")
    st.download_button(
        "Tải báo cáo",
        pipeline.to_markdown(report),
        file_name="bao-cao.txt",
        mime="text/plain",
        on_click="ignore",
        width="stretch",
    )


def show_conclusions(conclusions, knowledge):
    st.subheader("Kết luận")
    by_id = {item["id"]: item for item in knowledge}
    for conclusion in conclusions:
        verdict = conclusion["verdict"]
        with st.container(border=True):
            st.badge(pipeline.VERDICT_LABELS[verdict], color=VERDICT_COLORS[verdict])
            st.markdown(f"**{plain(conclusion['statement'].strip())}**\n\n{plain(conclusion['explanation'])}")
            for evidence_id in conclusion["evidence_ids"]:
                show_quote(by_id[evidence_id])
            st.caption(pipeline.BASIS_LABELS[conclusion["basis"]])


def show_quote(item):
    if item["location"]:
        st.markdown(f"> {plain(' '.join(item['quote'].split()))}")
    else:
        st.caption("Không tìm thấy câu trích này trong bài.")
