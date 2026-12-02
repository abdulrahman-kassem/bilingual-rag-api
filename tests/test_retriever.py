from app.store import DocumentStore, slugify
from app.text import tokenize

AR = (
    "عيادة النيل تعمل من الأحد إلى الخميس من التاسعة صباحًا حتى الخامسة مساءً، "
    "والعيادة مغلقة يوم الجمعة والسبت."
)
EN = (
    "Lab results are released to the patient portal within 48 hours of sample "
    "collection, and medical records are kept for five years."
)
BILLING = "الدفع بالبطاقة البنكية أو نقدًا متاح لغير المؤمن عليهم، وتصدر الفاتورة بعد كل زيارة."


def build_store() -> DocumentStore:
    store = DocumentStore(chunk_chars=300, chunk_overlap=50)
    store.add_document("مواعيد العيادة", AR, doc_id="hours-ar")
    store.add_document("Lab Results", EN, doc_id="lab-en")
    store.add_document("الدفع والفواتير", BILLING, doc_id="billing-ar")
    return store


def test_slugify_handles_arabic_titles():
    assert slugify("مواعيد العيادة") == "مواعيد-العيادة"
    assert slugify("Lab Results!") == "lab-results"


def test_arabic_question_ranks_arabic_document_first():
    store = build_store()
    hits = store.search("متى تفتح العيادة يوم الأحد؟", k=3)
    assert hits
    assert hits[0][0].doc_id == "hours-ar"


def test_english_question_ranks_english_document_first():
    store = build_store()
    hits = store.search("how long are lab results kept?", k=3)
    assert hits[0][0].doc_id == "lab-en"


def test_query_with_no_shared_terms_returns_nothing():
    store = build_store()
    assert store.search("bitcoin mining hardware", k=3) == []


def test_adding_a_document_replaces_the_same_id():
    store = build_store()
    before = store.chunk_count
    store.add_document("Lab Results", "Short replacement text about lab results.", doc_id="lab-en")
    assert store.document_count == 3
    assert store.chunk_count <= before
    assert store.get_document("lab-en").text.startswith("Short replacement")


def test_title_tokens_boost_matching_chunk():
    store = DocumentStore()
    store.add_document("Refund Policy", "Refunds are processed in ten working days.", doc_id="refund")
    store.add_document("Shipping Policy", "Orders ship within two working days.", doc_id="shipping")
    hits = store.search("refund policy", k=2)
    assert hits[0][0].doc_id == "refund"


def test_tokenize_is_stable_for_repeated_calls():
    assert tokenize("المواعيد") == tokenize("المواعيد")
