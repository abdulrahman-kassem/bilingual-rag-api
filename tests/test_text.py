from app.text import chunk_text, detect_language, normalize, split_sentences, stem, tokenize


def test_normalize_strips_diacritics_and_tatweel():
    assert normalize("أَهْـلاً بِكُمْ") == "اهلا بكم"


def test_normalize_folds_letter_variants():
    assert normalize("إدارة") == normalize("ادارة")
    assert normalize("مصطفى") == normalize("مصطفي")


def test_normalize_converts_arabic_indic_digits():
    assert normalize("١٢٣٤٥") == "12345"
    assert normalize("۰۱۲") == "012"


def test_tokenize_drops_stopwords_and_stems():
    tokens = tokenize("ما هي مواعيد عمل العيادة؟")
    assert "مواعيد" in tokens
    assert "عياد" in tokens  # ال + ة removed by the light stemmer
    assert "ما" not in tokens and "هي" not in tokens


def test_stem_never_shortens_below_three_characters():
    assert stem("باب") == "باب"
    assert stem("البيت") == "بيت"


def test_split_sentences_handles_arabic_question_mark():
    parts = split_sentences("كيف حالك؟ أنا بخير. شكرا")
    assert len(parts) == 3


def test_chunk_text_respects_max_chars_and_overlaps():
    text = "\n\n".join(f"الفقرة رقم {i} " + "كلمة " * 40 for i in range(6))
    chunks = chunk_text(text, max_chars=300, overlap=80)
    assert len(chunks) > 1
    assert all(len(chunk) <= 300 for chunk in chunks)
    first_words = set(chunks[0].split()[-6:])
    second_words = set(chunks[1].split()[:12])
    assert first_words & second_words


def test_chunk_text_keeps_short_document_whole():
    assert chunk_text("سطر واحد فقط", max_chars=500) == ["سطر واحد فقط"]


def test_detect_language():
    assert detect_language("مواعيد العيادة من الاحد الي الخميس") == "ar"
    assert detect_language("The clinic is open on Sunday") == "en"
