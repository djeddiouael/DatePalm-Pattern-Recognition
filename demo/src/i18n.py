"""Bilingual UI strings (English / Arabic) + RTL support.

Usage in pages::

    from src import i18n
    st.markdown(i18n.t("home.title"))

Language is stored in ``st.session_state["lang"]`` ("en" | "ar"), set by the
selector rendered in ``app.py``'s sidebar.
"""

from __future__ import annotations

import streamlit as st

from .i18n_fr import FR

LANG_KEY = "lang"

STR = {
    # ------------------------------------------------------------- common
    "common.disclaimer": {
        "en": "Academic research prototype — not a certified agricultural diagnostic system.",
        "ar": "نموذج بحثي أكاديمي — ليس نظام تشخيص زراعي معتمدًا.",
    },
    "common.language": {"en": "Language", "ar": "اللغة"},
    "common.download_csv": {"en": "Download CSV", "ar": "تحميل CSV"},

    # ------------------------------------------------------------- sidebar / app
    "app.subtitle": {
        "en": "Intelligent Date Palm Leaf Disease Recognition",
        "ar": "التعرف الذكي على أمراض أوراق النخيل",
    },
    "nav.home": {"en": "Home", "ar": "الرئيسية"},
    "nav.detection": {"en": "Disease Detection", "ar": "كشف الأمراض"},
    "nav.comparison": {"en": "Live Comparison", "ar": "المقارنة الحية"},
    "nav.analyze": {"en": "Image Analysis", "ar": "تحليل الصور"},
    "analyze.title": {"en": "Image Analysis", "ar": "تحليل الصور"},
    "analyze.subtitle": {
        "en": "Single image, batch or side-by-side comparison — all through the same validation gate.",
        "ar": "صورة واحدة أو دفعة أو مقارنة جنبًا إلى جنب — كلها عبر بوابة التحقق نفسها.",
    },
    "analyze.mode": {"en": "Analysis mode", "ar": "وضع التحليل"},
    "analyze.tab_single": {"en": "Single image", "ar": "صورة واحدة"},
    "analyze.tab_batch": {"en": "Batch", "ar": "دفعة"},
    "analyze.tab_compare": {"en": "Comparison", "ar": "مقارنة"},
    "nav.dataset": {"en": "Dataset Explorer", "ar": "مستكشف البيانات"},
    "nav.features": {"en": "Feature Space", "ar": "فضاء الخصائص"},
    "nav.performance": {"en": "Model Performance", "ar": "أداء النماذج"},
    "nav.ensemble": {"en": "Ensembles", "ar": "التجميعات"},
    "nav.errors": {"en": "Error Analysis", "ar": "تحليل الأخطاء"},
    "nav.experiments": {"en": "Experiments", "ar": "التجارب"},
    "nav.about": {"en": "About", "ar": "حول"},
    "nav.tech": {"en": "Technical Info", "ar": "معلومات تقنية"},
    "detection.upload_label": {
        "en": "Upload a date palm leaf image",
        "ar": "ارفع صورة ورقة نخيل",
    },
    "detection.model_label": {"en": "Model", "ar": "النموذج"},
    "detection.preview_fail_generic": {
        "en": "Preprocessing preview unavailable: {exc}",
        "ar": "معاينة المعالجة غير متوفرة: {exc}",
    },
    "detection.analysis_failed": {
        "en": "Analysis failed: {exc}",
        "ar": "فشل التحليل: {exc}",
    },
    "detection.invalid_image": {
        "en": "{exc}",
        "ar": "{exc}",
    },

    # ------------------------------------------------------------- home
    "home.h1": {"en": "DatePalm AI", "ar": "ذكاء النخيل"},
    "home.subtitle": {
        "en": "Intelligent Date Palm Leaf Disease Recognition",
        "ar": "التعرف الذكي على أمراض أوراق النخيل",
    },
    "home.tag": {"en": "Academic Research Prototype", "ar": "نموذج بحثي أكاديمي"},
    "home.hero_img": {
        "en": "Real dataset sample — Healthy leaf (Biskra dataset)",
        "ar": "عينة حقيقية من Dataset — ورقة سليمة (مجموعة بسكرة)",
    },
    "home.stat_classes": {"en": "Supported classes", "ar": "الأصناف المدعومة"},
    "home.stat_models": {"en": "Verified models", "ar": "النماذج المتحقق منها"},
    "home.stat_acc": {"en": "Best test accuracy", "ar": "أفضل دقة في الاختبار"},
    "home.how_title": {"en": "How it works", "ar": "كيف يعمل"},
    "home.how_text": {
        "en": "Upload a photo of a date palm leaf and DatePalm AI runs **real inference** with the project's trained models — the same preprocessing and features used during training.",
        "ar": "ارفع صورة لورقة نخيل وسيقوم DatePalm AI بتنفيذ **استدلال حقيقي** باستخدام النماذج المدربة في المشروع — بنفس المعالجة والاستخراج المستخدمين أثناء التدريب.",
    },
    "home.step_upload": {"en": "Upload", "ar": "رفع"},
    "home.step_upload_v": {"en": "Leaf image", "ar": "صورة الورقة"},
    "home.step_pre": {"en": "Preprocess", "ar": "المعالجة"},
    "home.step_pre_v": {"en": "HOG + LBP / CNN", "ar": "HOG + LBP / CNN"},
    "home.step_inf": {"en": "Inference", "ar": "الاستدلال"},
    "home.step_inf_v": {"en": "Trained models", "ar": "نماذج مدربة"},
    "home.step_out": {"en": "Output", "ar": "النتيجة"},
    "home.step_out_v": {"en": "Disease class", "ar": "صنف المرض"},
    "home.detect_title": {"en": "What it detects", "ar": "ماذا يكشف"},
    "home.classes_title": {"en": "Disease classes", "ar": "أصناف الأمراض"},
    "home.models_title": {"en": "Model status", "ar": "حالة النماذج"},
    "home.cta": {"en": "Start analysis", "ar": "ابدأ التحليل"},
    "home.cta_note": {
        "en": "Analysis runs entirely in your browser session — images are processed on the server and not stored.",
        "ar": "يعمل التحليل بالكامل في جلسة متصفحك — تتم معالجة الصور على الخادم ولا يتم تخزينها.",
    },

    # ------------------------------------------------------------- detection
    "detection.title": {"en": "Disease Detection", "ar": "كشف الأمراض"},
    "detection.subtitle": {
        "en": "Upload a leaf image and run real model inference.",
        "ar": "ارفع صورة ورقة وقم بتنفيذ استدلال حقيقي للنموذج.",
    },
    "detection.ready": {"en": "ready", "ar": "جاهز"},
    "detection.unavailable": {"en": "unavailable", "ar": "غير متوفر"},
    "detection.dropzone": {
        "en": "Drop an image here",
        "ar": "أسقط صورة هنا",
    },
    "detection.uploader_help": {
        "en": "JPG, JPEG or PNG · max 10 MB · drag & drop supported",
        "ar": "JPG أو JPEG أو PNG · بحد أقصى 10 ميغا · السحب والإفلات مدعوم",
    },
    "detection.too_large": {"en": "File exceeds the 10 MB limit.", "ar": "الملف يتجاوز حد 10 ميغا."},
    "detection.preview_fail": {
        "en": "Preview unavailable — the file may be corrupted.",
        "ar": "المعاينة غير متوفرة — قد يكون الملف تالفًا.",
    },
    "detection.classes_title": {"en": "Supported classes", "ar": "الأصناف المدعومة"},
    "detection.select_model": {"en": "Select model", "ar": "اختر النموذج"},
    "detection.no_models": {
        "en": "No verified model checkpoints are available.",
        "ar": "لا تتوفر نقاط تحقق (checkpoints) موثقة للنماذج.",
    },
    "detection.empty_info": {
        "en": "**How analysis works:** upload a leaf photo → the system validates the image (format, quality, domain match, uncertainty) → only then does the model classify. Images outside the supported domain are rejected, never forced into a class.",
        "ar": "**كيف يعمل التحليل:** ارفع صورة الورقة → يتحقق النظام من الصورة (الصيغة، الجودة، تطابق المجال، عدم اليقين) → عندها فقط يصنّف النموذج. الصور خارج المجال المدعوم تُرفض ولا تُجبر على صنف معين.",
    },
    "detection.analyze": {"en": "Analyze image", "ar": "حلّل الصورة"},
    "detection.validating": {
        "en": "Validating image domain & uncertainty…",
        "ar": "جارٍ التحقق من مجال الصورة ودرجة اليقين…",
    },
    "detection.failed": {"en": "Analysis failed", "ar": "فشل التحليل"},
    "detection.not_enabled": {
        "en": "inference is not yet enabled (checkpoint/class-mapping verification pending).",
        "ar": "الاستدلال غير مفعّل بعد (في انتظار التحقق من الـ checkpoint وتطابق الأصناف).",
    },
    "detection.running_deep": {
        "en": "Running {model} inference…",
        "ar": "جارٍ تشغيل استدلال {model}…",
    },
    "detection.blocked_by_gate": {
        "en": "Classification skipped — the image failed domain validation. No prediction was produced.",
        "ar": "تم تخطي التصنيف — الصورة لم تجتز التحقق من المجال. لم يُنتج أي تنبؤ.",
    },
    "detection.blocked_by_match": {
        "en": "Classification blocked — this image does not resemble any dataset sample (external image).",
        "ar": "التصنيف محظور — هذه الصورة لا تشبه أي عينة من البيانات (صورة خارجية).",
    },
    "detection.model_missing": {
        "en": "Model artifact not found. Copy E2_SVM.joblib into demo/models/.",
        "ar": "ملف النموذج غير موجود. انسخ E2_SVM.joblib إلى demo/models/.",
    },
    "detection.calib_missing": {
        "en": "Calibration artifact missing — run tools/build_calibration.py.",
        "ar": "ملف المعايرة غير موجود — شغّل tools/build_calibration.py.",
    },
    "detection.after_gate": {
        "en": "Classification was performed only after the image passed domain and uncertainty validation.",
        "ar": "تم التصنيف فقط بعد اجتياز الصورة لبوابة التحقق من المجال ودرجة اليقين.",
    },
    "detection.compare_link": {"en": "Compare models", "ar": "قارن النماذج"},
    "detection.expander": {"en": "Preprocessing pipeline (SVM + LBP)", "ar": "خط المعالجة (SVM + LBP)"},
    "detection.exp_caption": {
        "en": "The exact transformations applied before feature extraction: EXIF correction → grayscale → 128×128 resize → HOG + spatial LBP.",
        "ar": "التحويلات الدقيقة المطبقة قبل استخراج الخصائص: تصحيح EXIF ← تدرج رمادي ← تصغير 128×128 ← HOG + LBP مكاني.",
    },
    "detection.feat_dims": {
        "en": "Feature vector: HOG {hog} + spatial LBP {lbp} = {total} dimensions",
        "ar": "متجه الخصائص: HOG {hog} + LBP مكاني {lbp} = {total} بُعدًا",
    },
    "detection.axes": {
        "en": ["Original", "Grayscale 128×128", "LBP map (uniform)", "HOG cells"],
        "ar": ["الأصلية", "تدرج رمادي 128×128", "خريطة LBP (uniform)", "خلايا HOG"],
    },

    # ------------------------------------------------------------- gate (abstention)
    "gate.accepted": {
        "en": "Image accepted — domain and uncertainty checks passed",
        "ar": "الصورة مقبولة — اجتازت فحوصات المجال ودرجة اليقين",
    },
    "gate.uncertain": {
        "en": "Uncertain — classification not performed",
        "ar": "غير مؤكد — لم يتم التصنيف",
    },
    "gate.rejected": {
        "en": "Rejected — classification not performed",
        "ar": "مرفوضة — لم يتم التصنيف",
    },
    "gate.metrics": {"en": "Validation metrics", "ar": "مقاييس التحقق"},
    # reason codes -> text (params interpolated)
    "reason.invalid_image": {
        "en": "The uploaded file is not a valid image.",
        "ar": "الملف المرفوع ليس صورة صالحة.",
    },
    "reason.unsupported_type": {
        "en": "Unsupported file type '{ext}'. Please upload JPG, JPEG or PNG.",
        "ar": "نوع ملف غير مدعوم '{ext}'. ارفع JPG أو JPEG أو PNG.",
    },
    "reason.too_small": {
        "en": "Image too small ({w}×{h}px) — minimum {min}px per side.",
        "ar": "الصورة صغيرة جدًا ({w}×{h}px) — الحد الأدنى {min} بكسل لكل ضلع.",
    },
    "reason.blank": {
        "en": "Image appears blank or severely over/under-exposed.",
        "ar": "تبدو الصورة فارغة أو شديدة التعريض/التعتيم.",
    },
    "reason.ood_reject": {
        "en": "Unsupported image domain — the leaf photo does not resemble the project dataset closely enough.",
        "ar": "مجال صورة غير مدعوم — صورة الورقة لا تشبه بيانات المشروع بما يكفي.",
    },
    "reason.uncertainty_high": {
        "en": "Prediction uncertainty too high — the model cannot separate this image confidently from the decision boundary.",
        "ar": "عدم يقين التنبؤ مرتفع جدًا — لا يستطيع النموذج فصل هذه الصورة بثقة عن حد القرار.",
    },
    "reason.domain_edge": {
        "en": "Image is near the edge of the supported domain",
        "ar": "الصورة قريبة من حافة المجال المدعوم",
    },
    "reason.dataset_external": {
        "en": "Image does not resemble any dataset sample — external images are not classified.",
        "ar": "الصورة لا تشبه أي عينة من البيانات — الصور الخارجية لا تُصنَّف.",
    },
    "gate.check.ood_distance": {"en": "OOD distance", "ar": "مسافة OOD"},
    "gate.check.ood_reject_threshold": {"en": "reject threshold", "ar": "عتبة الرفض"},
    "gate.check.ood_uncertain_threshold": {"en": "uncertain threshold", "ar": "عتبة عدم اليقين"},
    "gate.check.matches_reference_sample": {"en": "matches dataset sample", "ar": "تطابق مع عينة من البيانات"},
    "gate.check.decision_margin": {"en": "decision margin", "ar": "هامش القرار"},
    "gate.check.margin_reject_threshold": {"en": "reject threshold", "ar": "عتبة الرفض"},
    "gate.check.margin_uncertain_threshold": {"en": "uncertain threshold", "ar": "عتبة عدم اليقين"},

    # ------------------------------------------------------------- result card
    "result.prediction": {"en": "Prediction", "ar": "التنبؤ"},
    "result.model": {"en": "Model", "ar": "النموذج"},
    "result.time": {"en": "Inference time", "ar": "زمن الاستدلال"},
    "result.no_probs": {
        "en": "This model does not provide calibrated probabilities — no confidence score is shown.",
        "ar": "هذا النموذج لا يوفر احتمالات معايرة — لا يتم عرض درجة ثقة.",
    },
    "result.probabilities": {"en": "Class probabilities", "ar": "احتمالات الأصناف"},

    # class names / descriptions
    "class.0": {"en": "Brown Leaf Spot", "ar": "البقعة البنية"},
    "class.1": {"en": "Healthy", "ar": "سليمة"},
    "class.2": {"en": "White Cochineal", "ar": "القشرية البيضاء"},
    "class.0.desc": {
        "en": "Fungal disease (Mycosphaerella tassiana) causing brown spotting and necrotic lesions on leaflets.",
        "ar": "مرض فطري (Mycosphaerella tassiana) يسبب بقعًا بنية وآفات نخرية على الوريقات.",
    },
    "class.1.desc": {
        "en": "No visible disease or pest damage detected by the model.",
        "ar": "لا يوجد مرض أو أضرار آفات مرئية اكتشفها النموذج.",
    },
    "class.2.desc": {
        "en": "Infestation by the white cochineal scale insect (Parlatoria blanchardi), appearing as white waxy deposits.",
        "ar": "إصابة بحشرة القشرية البيضاء (Parlatoria blanchardi) وتظهر كترسبات شمعية بيضاء.",
    },
    "class.0.sci": {"en": "Mycosphaerella tassiana", "ar": "Mycosphaerella tassiana"},
    "class.1.sci": {"en": "No visible disease", "ar": "لا مرض مرئي"},
    "class.2.sci": {"en": "Parlatoria blanchardi", "ar": "Parlatoria blanchardi"},

    # ------------------------------------------------------------- comparison
    "comparison.title": {"en": "Model Comparison", "ar": "مقارنة النماذج"},
    "comparison.subtitle": {
        "en": "Run the same image through every verified model and compare outputs.",
        "ar": "شغّل نفس الصورة عبر كل نموذج موثّق وقارن النتائج.",
    },
    "comparison.checkpoint_missing": {"en": "checkpoint missing", "ar": "checkpoint مفقود"},
    "comparison.upload": {"en": "Upload an image to compare", "ar": "ارفع صورة للمقارنة"},
    "comparison.models_title": {"en": "Models to run", "ar": "النماذج المراد تشغيلها"},
    "comparison.select_models": {"en": "Select models", "ar": "اختر النماذج"},
    "comparison.no_models": {"en": "No verified models are available.", "ar": "لا توجد نماذج موثقة متاحة."},
    "comparison.caption": {
        "en": "Only models with verified checkpoints and implemented inference are listed. Validation-set predictions are never reused as live results.",
        "ar": "فقط النماذج ذات الـ checkpoints الموثقة والاستدلال المنفذ مدرجة. لا تُعاد استخدام تنبؤات مجموعة التحقق كنتائج حية.",
    },
    "comparison.empty_info": {
        "en": "Upload an image above, select the models to run, then compare their live predictions. The abstention gate runs first — rejected or uncertain images are not classified.",
        "ar": "ارفع صورة أعلاه، اختر النماذج، ثم قارن تنبؤاتها الحية. تعمل بوابة الامتناع أولاً — الصور المرفوضة أو غير المؤكدة لا تُصنّف.",
    },
    "comparison.compare": {"en": "Compare predictions", "ar": "قارن التنبؤات"},
    "comparison.running": {"en": "Running models…", "ar": "جارٍ تشغيل النماذج…"},
    "comparison.running_one": {"en": "Running {model}…", "ar": "جارٍ تشغيل {model}…"},
    "comparison.not_enabled": {
        "en": "inference not yet enabled.",
        "ar": "الاستدلال غير مفعّل بعد.",
    },
    "comparison.results": {"en": "Results", "ar": "النتائج"},
    "comparison.col_model": {"en": "Model", "ar": "النموذج"},
    "comparison.col_pred": {"en": "Prediction", "ar": "التنبؤ"},
    "comparison.col_time": {"en": "Inference time (ms)", "ar": "زمن الاستدلال (ms)"},
    "comparison.col_probs": {"en": "Probabilities", "ar": "الاحتمالات"},
    "comparison.yes": {"en": "Yes", "ar": "نعم"},
    "comparison.no": {"en": "No", "ar": "لا"},
    "comparison.time_chart": {"en": "Inference time", "ar": "زمن الاستدلال"},
    "comparison.probs_chart": {"en": "Class probabilities", "ar": "احتمالات الأصناف"},
    "comparison.no_probs": {
        "en": "None of the executed models provides calibrated probabilities (SVM uses probability=False).",
        "ar": "لا يوفر أي من النماذج المنفذة احتمالات معايرة (SVM يستخدم probability=False).",
    },
    "comparison.back": {"en": "Back to single-image analysis", "ar": "العودة إلى تحليل صورة واحدة"},

    # ------------------------------------------------------------- dataset
    "dataset.title": {"en": "Dataset Explorer", "ar": "مستكشف البيانات"},
    "dataset.subtitle": {
        "en": "Biskra Date Palm Leaf Image Dataset — official 70/15/15 split (seed 42).",
        "ar": "مجموعة صور أوراق نخيل بسكرة — التقسيم الرسمي 70/15/15 (بذرة 42).",
    },
    "dataset.overview": {"en": "Dataset overview", "ar": "نظرة عامة على البيانات"},
    "dataset.total_clean": {"en": "Total images (clean)", "ar": "إجمالي الصور (منظفة)"},
    "dataset.raw": {"en": "Raw images", "ar": "الصور الخام"},
    "dataset.classes": {"en": "Classes", "ar": "الأصناف"},
    "dataset.dupes": {"en": "Duplicates removed", "ar": "التكرارات المحذوفة"},
    "dataset.source": {"en": "Source", "ar": "المصدر"},
    "dataset.license": {"en": "License", "ar": "الرخصة"},
    "dataset.academic": {"en": "academic use", "ar": "استخدام أكاديمي"},
    "dataset.per_split": {"en": "Class distribution per split", "ar": "توزيع الأصناف حسب التقسيم"},
    "dataset.chart1": {"en": "Images per class and split", "ar": "الصور حسب الصنف والتقسيم"},
    "dataset.chart2": {"en": "Overall class distribution", "ar": "التوزيع العام للأصناف"},
    "dataset.chart3": {"en": "Split composition per class (stacked)", "ar": "تركيب التقسيم لكل صنف (مكدس)"},
    "dataset.chart4": {"en": "Test-split class balance", "ar": "توازن الأصناف في مجموعة الاختبار"},
    "dataset.images": {"en": "Images", "ar": "الصور"},
    "dataset.split": {"en": "Split", "ar": "التقسيم"},
    "dataset.class_col": {"en": "Class", "ar": "الصنف"},
    "dataset.test": {"en": "Test", "ar": "اختبار"},
    "dataset.train": {"en": "Train", "ar": "تدريب"},
    "dataset.val": {"en": "Val", "ar": "تحقق"},
    "dataset.mean_line": {"en": "mean", "ar": "المتوسط"},
    "dataset.cleaning": {"en": "Cleaning & integrity notes", "ar": "ملاحظات التنظيف والسلامة"},
    "dataset.split_summary": {"en": "Split summary", "ar": "ملخص التقسيم"},
    "dataset.images_col": {"en": "images", "ar": "الصور"},
    "dataset.pct_col": {"en": "pct", "ar": "النسبة"},
    "dataset.caption": {
        "en": "Dataset images are not distributed with the repository; distributions are computed from the official split file `data/splits/split_70_15_15_seed42.json`.",
        "ar": "صور البيانات غير مرفقة مع المستودع؛ يتم حساب التوزيعات من ملف التقسيم الرسمي.",
    },

    # ------------------------------------------------------------- features
    "features.title": {"en": "Feature Space Explorer", "ar": "مستكشف فضاء الخصائص"},
    "features.subtitle": {
        "en": "Interactive PCA and t-SNE projections of the learned feature embeddings (validation split, n = 399).",
        "ar": "إسقاطات PCA وt-SNE تفاعلية للخصائص المتعلمة (مجموعة التحقق، n = 399).",
    },
    "features.model": {"en": "Embedding model", "ar": "نموذج التضمين"},
    "features.projection": {"en": "Projection", "ar": "الإسقاط"},
    "features.pca": {"en": "PCA", "ar": "PCA"},
    "features.tsne": {"en": "t-SNE", "ar": "t-SNE"},
    "features.unavailable": {
        "en": "Embedding coordinates are not available for this model/projection.",
        "ar": "إحداثيات التضمين غير متوفرة لهذا النموذج/الإسقاط.",
    },
    "features.scatter_title": {
        "en": "{model} — {kind} 2D projection (validation features)",
        "ar": "{model} — إسقاط {kind} ثنائي الأبعاد (خصائص التحقق)",
    },
    "features.true_class": {"en": "True class", "ar": "الصنف الحقيقي"},
    "features.sample_id": {"en": "Sample", "ar": "العينة"},
    "features.stats_title": {"en": "Embedding statistics", "ar": "إحصاءات التضمين"},
    "features.dims": {"en": "Feature dimensions", "ar": "أبعاد الخصائص"},
    "features.samples": {"en": "Samples", "ar": "العينات"},
    "features.pc1": {"en": "PC1 variance", "ar": "تباين PC1"},
    "features.pc2": {"en": "PC2 variance", "ar": "تباين PC2"},
    "features.silhouette": {
        "en": "Silhouette score (PCA-10): **{v}** — higher values indicate better class separation.",
        "ar": "درجة silhouette (PCA-10): **{v}** — القيم الأعلى تعني فصلًا أفضل للأصناف.",
    },
    "features.cross_title": {"en": "Cross-model feature comparison", "ar": "مقارنة الخصائص بين النماذج"},
    "features.sep_title": {
        "en": "Class separability of feature spaces (silhouette score, higher = better)",
        "ar": "قابلية فصل فضاءات الخصائص (silhouette، الأعلى = أفضل)",
    },
    "features.sep_axis": {"en": "Silhouette score", "ar": "درجة silhouette"},
    "features.caption": {
        "en": "Coordinates are the actual PCA/t-SNE projections computed during the Phase 4 feature analysis on validation features — not regenerated here.",
        "ar": "الإحداثيات هي إسقاطات PCA/t-SNE الفعلية المحسوبة خلال تحليل الخصائص على بيانات التحقق — لا تُعاد توليدها هنا.",
    },

    # ------------------------------------------------------------- performance
    "perf.title": {"en": "Model Performance", "ar": "أداء النماذج"},
    "perf.subtitle": {
        "en": "All figures below are computed on the official test split (n = 399) — the single final evaluation stage of the project.",
        "ar": "كل الأشكال أدناه محسوبة على مجموعة الاختبار الرسمية (n = 399) — مرحلة التقييم النهائية الوحيدة للمشروع.",
    },
    "perf.headline": {"en": "Headline metrics", "ar": "المقاييس الرئيسية"},
    "perf.acc_title": {"en": "Test accuracy by model / ensemble", "ar": "دقة الاختبار حسب النموذج / التجميعة"},
    "perf.metric_label": {"en": "Metric to compare", "ar": "المقياس للمقارنة"},
    "perf.metric_title": {"en": "{m} — test split", "ar": "{m} — مجموعة الاختبار"},
    "perf.full_table": {"en": "Full metrics table", "ar": "جدول المقاييس الكامل"},
    "perf.radar": {"en": "Multi-metric radar", "ar": "رادار متعدد المقاييس"},
    "perf.radar_title": {"en": "Model profiles on the test split", "ar": "ملفات النماذج على مجموعة الاختبار"},
    "perf.radar_note": {
        "en": "Radial axis starts at 0.85 to make differences visible.",
        "ar": "يبدأ المحور الشعاعي عند 0.85 لجعل الفروق واضحة.",
    },
    "perf.perclass_title": {"en": "Per-class performance (F1-score)", "ar": "الأداء لكل صنف (F1)"},
    "perf.perclass_chart": {"en": "Per-class F1 on the test split", "ar": "F1 لكل صنف في الاختبار"},
    "perf.cm_title": {"en": "Confusion matrices", "ar": "مصفوفات الارتباك"},
    "perf.cm_caption": {"en": "Test split · counts of true vs predicted class.", "ar": "مجموعة الاختبار · عدد الحقيقي مقابل المتوقع."},
    "perf.select_model": {"en": "Select model", "ar": "اختر النموذج"},
    "perf.normalize": {"en": "Normalize rows (recall view)", "ar": "تطبيع الصفوف (عرض الاستدعاء)"},
    "perf.cm_chart_title": {"en": "Confusion matrix — {m} (test)", "ar": "مصفوفة الارتباك — {m} (اختبار)"},
    "perf.cm_note": {
        "en": "Diagonal = correct predictions. Off-diagonal cells show which true class was confused with which prediction.",
        "ar": "القطر = تنبؤات صحيحة. الخلايا خارج القطر تُظهر أي صنف حقيقي التُبس بأي تنبؤ.",
    },
    "perf.metric_names": {
        "en": {"accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
               "precision_macro": "Precision (macro)", "recall_macro": "Recall (macro)",
               "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)"},
        "ar": {"accuracy": "الدقة", "balanced_accuracy": "الدقة المتوازنة",
               "precision_macro": "الدقة (macro)", "recall_macro": "الاستدعاء (macro)",
               "f1_macro": "F1 (macro)", "f1_weighted": "F1 (weighted)"},
    },
    "perf.model_names": {
        "en": {"svm_lbp": "SVM + LBP", "resnet50": "ResNet50", "simclr": "SimCLR",
               "hard_voting": "Hard Voting", "stacking_logistic_regression": "Stacking (LR)"},
        "ar": {"svm_lbp": "SVM + LBP", "resnet50": "ResNet50", "simclr": "SimCLR",
               "hard_voting": "التصويت الصلب", "stacking_logistic_regression": "التكديس (LR)"},
    },

    # ------------------------------------------------------------- ensemble
    "ens.title": {"en": "Ensemble Learning", "ar": "التعلم التجميعي"},
    "ens.subtitle": {
        "en": "Combining the three base models without retraining them (test split, n = 399).",
        "ar": "دمج النماذج الأساسية الثلاثة دون إعادة تدريبها (مجموعة الاختبار، n = 399).",
    },
    "ens.how_title": {"en": "How the ensembles work", "ar": "كيف تعمل التجميعات"},
    "ens.hard_title": {"en": "Hard Voting", "ar": "التصويت الصلب"},
    "ens.hard_body": {
        "en": "Each base model votes for one class; the class with the most votes wins. No probabilities required — works with any classifier.",
        "ar": "كل نموذج أساسي يصوت لصنف واحد؛ يفوز الصنف صاحب الأكثرية. لا حاجة لاحتمالات — يعمل مع أي مصنف.",
    },
    "ens.stack_title": {"en": "Stacking", "ar": "التكديس"},
    "ens.stack_body": {
        "en": "Base-model predictions become meta-features for a logistic-regression meta-classifier, trained only on **out-of-fold train predictions** (leakage-safe). It outputs genuine class probabilities.",
        "ar": "تنبؤات النماذج الأساسية تصبح سمات فوقية لمصنف لوجستي مدرب فقط على **تنبؤات التدريب خارج الطيات** (آمن من التسرب). يُخرج احتمالات أصناف حقيقية.",
    },
    "ens.compare_title": {"en": "Base models vs ensembles", "ar": "النماذج الأساسية مقابل التجميعات"},
    "ens.f1_title": {"en": "Macro F1 — base models vs ensembles (test)", "ar": "F1 الكلي — الأساسية مقابل التجميعات (اختبار)"},
    "ens.metrics_title": {"en": "Key metrics — test split", "ar": "المقاييس الرئيسية — مجموعة الاختبار"},
    "ens.kind_base": {"en": "Base model", "ar": "نموذج أساسي"},
    "ens.kind_ens": {"en": "Ensemble", "ar": "تجميعة"},
    "ens.stack_probs_title": {"en": "Stacking meta-classifier probabilities (test set analysis)", "ar": "احتمالات المصنف التجميعي (تحليل مجموعة الاختبار)"},
    "ens.stack_probs_caption": {
        "en": "Distribution of the stacking ensemble's predicted probabilities across the 399 test images. These are analysis statistics — not live predictions.",
        "ar": "توزيع الاحتمالات المتنبأة للتجميعة عبر 399 صورة اختبار. هذه إحصاءات تحليلية — وليست تنبؤات حية.",
    },
    "ens.prob_dist_title": {"en": "Stacking predicted-probability distribution (test set)", "ar": "توزيع الاحتمالات المتنبأة (مجموعة الاختبار)"},
    "ens.conf_title": {"en": "Confidence summary", "ar": "ملخص الثقة"},
    "ens.statistic": {"en": "Statistic", "ar": "الإحصائية"},
    "ens.confidence": {"en": "Confidence", "ar": "الثقة"},
    "ens.mean": {"en": "Mean", "ar": "المتوسط"},
    "ens.median": {"en": "Median", "ar": "الوسيط"},
    "ens.min": {"en": "Min", "ar": "الأدنى"},
    "ens.max": {"en": "Max", "ar": "الأقصى"},
    "ens.std": {"en": "Std", "ar": "الانحراف المعياري"},
    "ens.cm_title": {"en": "Ensemble confusion matrices", "ar": "مصفوفات ارتباك التجميعات"},
    "ens.predicted": {"en": "Predicted", "ar": "المتوقع"},
    "ens.true": {"en": "True", "ar": "الحقيقي"},

    # ------------------------------------------------------------- errors
    "errors.title": {"en": "Error Analysis", "ar": "تحليل الأخطاء"},
    "errors.subtitle": {
        "en": "Misclassification patterns observed on the validation split (n = 399) — the split used for model selection.",
        "ar": "أنماط سوء التصنيف المرصودة في مجموعة التحقق (n = 399) — مجموعة اختيار النماذج.",
    },
    "errors.conf_title": {"en": "Dominant confusion pairs", "ar": "أزواج الالتباس السائدة"},
    "errors.col_model": {"en": "Model", "ar": "النموذج"},
    "errors.col_true": {"en": "True class", "ar": "الصنف الحقيقي"},
    "errors.col_pred": {"en": "Predicted as", "ar": "تنبأ بـ"},
    "errors.col_count": {"en": "Count", "ar": "العدد"},
    "errors.col_errors": {"en": "Model errors", "ar": "أخطاء النموذج"},
    "errors.col_share": {"en": "Share of model errors", "ar": "حصة أخطاء النموذج"},
    "errors.conf_chart": {"en": "True class → predicted class confusion counts", "ar": "التباس الصنف الحقيقي ← المتوقع"},
    "errors.col_misclassified": {"en": "Misclassified samples", "ar": "عينات مسيئة التصنيف"},
    "errors.perclass_title": {"en": "Per-class error rates", "ar": "معدلات الخطأ لكل صنف"},
    "errors.perclass_chart": {"en": "Error rate by true class", "ar": "معدل الخطأ حسب الصنف الحقيقي"},
    "errors.true_class": {"en": "True class", "ar": "الصنف الحقيقي"},
    "errors.error_rate": {"en": "Error rate", "ar": "معدل الخطأ"},
    "errors.support": {"en": "Support", "ar": "الدعم"},
    "errors.errors": {"en": "Errors", "ar": "الأخطاء"},
    "errors.mis_title": {"en": "Misclassified samples", "ar": "عينات مسيئة التصنيف"},
    "errors.mis_caption": {
        "en": "{n} misclassified samples for {m} on validation.",
        "ar": "{n} عينة مسيئة التصنيف لـ {m} في التحقق.",
    },
    "errors.col_image": {"en": "Image", "ar": "الصورة"},
    "errors.col_predicted": {"en": "Predicted", "ar": "المتوقع"},
    "errors.download": {"en": "Download misclassified CSV", "ar": "تحميل CSV للأخطاء"},

    # ------------------------------------------------------------- experiments
    "exp.title": {"en": "Training & Experiments", "ar": "التدريب والتجارب"},
    "exp.subtitle": {
        "en": "Real training histories and comparative classical experiments — only artifacts that exist in the repository are shown.",
        "ar": "سجلّات تدريب حقيقية وتجارب كلاسيكية مقارنة — تُعرض فقط الملفات الموجودة في المستودع.",
    },
    "exp.rn_title": {"en": "ResNet50 supervised training (10 epochs)", "ar": "تدريب ResNet50 الموجه (10 دورات)"},
    "exp.loss_title": {"en": "Loss curves", "ar": "منحنيات الخسارة"},
    "exp.acc_title": {"en": "Accuracy curves", "ar": "منحنيات الدقة"},
    "exp.train_loss": {"en": "Train loss", "ar": "خسارة التدريب"},
    "exp.val_loss": {"en": "Val loss", "ar": "خسارة التحقق"},
    "exp.train_acc": {"en": "Train acc", "ar": "دقة التدريب"},
    "exp.val_acc": {"en": "Val acc", "ar": "دقة التحقق"},
    "exp.epoch": {"en": "Epoch", "ar": "الدورة"},
    "exp.loss": {"en": "Loss", "ar": "الخسارة"},
    "exp.acc": {"en": "Accuracy", "ar": "الدقة"},
    "exp.no_history": {"en": "ResNet50 training history not found.", "ar": "سجل تدريب ResNet50 غير موجود."},
    "exp.rn_caption": {
        "en": "Source: `results/metrics/resnet50_history.json` (supervised baseline notebook). SimCLR training curves exist only as a saved figure — no numeric history was exported, so no curve is reconstructed here.",
        "ar": "المصدر: resnet50_history.json. منحنيات SimCLR موجودة كصورة فقط — لم يُصدَّر سجل رقمي لذا لا تُعاد بناء أي منحنى هنا.",
    },
    "exp.lbp_title": {"en": "LBP comparative study (classical experiments)", "ar": "دراسة LBP المقارنة (تجارب كلاسيكية)"},
    "exp.lc_title": {"en": "Learning curves — validation accuracy vs training-set size", "ar": "منحنيات التعلم — دقة التحقق مقابل حجم التدريب"},
    "exp.experiment": {"en": "Experiment", "ar": "التجربة"},
    "exp.val_acc_line": {"en": "Validation accuracy", "ar": "دقة التحقق"},
    "exp.train_acc_line": {"en": "Train accuracy", "ar": "دقة التدريب"},
    "exp.train_size": {"en": "Training set size (%)", "ar": "حجم مجموعة التدريب (%)"},
    "exp.acc_pct": {"en": "Accuracy (%)", "ar": "الدقة (%)"},
    "exp.gap_title": {"en": "Generalization gap (train − val) vs training size", "ar": "فجوة التعميم (تدريب − تحقق) مقابل الحجم"},
    "exp.gap_axis": {"en": "Gap (points)", "ar": "الفجوة (نقاط)"},
    "exp.ranking_title": {"en": "Experiment ranking (validation accuracy)", "ar": "ترتيب التجارب (دقة التحقق)"},
    "exp.ranking_chart": {"en": "Validation accuracy across all classical experiments", "ar": "دقة التحقق عبر كل التجارب الكلاسيكية"},
    "exp.download_comp": {"en": "Download comparative metrics CSV", "ar": "تحميل CSV المقاييس المقارنة"},

    # ------------------------------------------------------------- about
    "about.title": {"en": "About the Project", "ar": "حول المشروع"},
    "about.intro": {
        "en": "DatePalm AI is the interactive demonstration of an academic research project on **robust and explainable recognition of date palm leaf diseases and pests under real-field conditions**, using Pattern Recognition, Self-Supervised Learning, and Ensemble Methods.",
        "ar": "DatePalm AI هو العرض التفاعلي لمشروع بحثي أكاديمي حول **التعرف القوي والقابل للتفسير على أمراض وآفات أوراق النخيل تحت ظروف ميدانية حقيقية**، باستخدام التعرف على الأنماط والتعلم الذاتي غير الموجه وطرق التجميع.",
    },
    "about.rq_title": {"en": "Research question", "ar": "سؤال البحث"},
    "about.rq": {
        "en": "Can self-supervised representations and ensemble learning improve the generalization and reliability of date palm leaf disease recognition under real-world conditions, compared with conventional supervised approaches?",
        "ar": "هل يمكن للتمثيلات ذاتية الإشراف والتعلم التجميعي تحسين التعميم وموثوقية التعرف على أمراض أوراق النخيل في ظروف واقعية مقارنة بالأساليب الموجهة التقليدية؟",
    },
    "about.workflow_title": {"en": "Workflow", "ar": "سير العمل"},
    "about.workflow": {
        "en": "**Image Upload → Preprocessing → Feature Extraction / Model Inference → Prediction → Result**",
        "ar": "**رفع الصورة ← المعالجة ← استخراج الخصائص / استدلال النموذج ← التنبؤ ← النتيجة**",
    },
    "about.stat_imgs": {"en": "Labeled images", "ar": "صور موسومة"},
    "about.stat_split": {"en": "Train / Val / Test split", "ar": "تقسيم تدريب / تحقق / اختبار"},
    "about.stat_classes": {"en": "Disease classes", "ar": "أصناف الأمراض"},
    "about.dataset_title": {"en": "Dataset", "ar": "مجموعة البيانات"},
    "about.dataset_body": {
        "en": "The **Biskra Date Palm Leaf Image Dataset** (academic use), collected in Biskra, Algeria. Official split: train 1,861 / validation 399 / test 399 images (seed 42).",
        "ar": "**مجموعة صور أوراق نخيل بسكرة** (استخدام أكاديمي)، مُجمّعة في بسكرة، الجزائر. التقسيم الرسمي: تدريب 1861 / تحقق 399 / اختبار 399 صورة (بذرة 42).",
    },
    "about.models_title": {"en": "Models", "ar": "النماذج"},
    "about.models_body": {
        "en": "- **SVM + LBP** — classical baseline: HOG + spatial LBP features (8,260 dims) with an RBF SVM. Test accuracy ≈ 90.2%.\n- **ResNet50** — supervised deep baseline (fine-tuned). Test accuracy ≈ 99.5%.\n- **SimCLR** — self-supervised ResNet50 encoder + linear head. Test accuracy ≈ 99.5%.\n- **Ensembles** — hard voting and stacking reach ≈ 99.75% on the test split.",
        "ar": "- **SVM + LBP** — خط أساس كلاسيكي: خصائص HOG + LBP مكاني (8260 بُعدًا) مع SVM بنواة RBF. دقة الاختبار ≈ 90.2%.\n- **ResNet50** — خط أساس عميق موجه (مُحسّن دقيقًا). دقة الاختبار ≈ 99.5%.\n- **SimCLR** — مشفر ResNet50 ذاتي الإشراف + رأس خطي. دقة الاختبار ≈ 99.5%.\n- **التجميعات** — التصويت الصلب والتكديس يبلغان ≈ 99.75% في الاختبار.",
    },
    "about.team_title": {"en": "Research team", "ar": "فريق البحث"},
    "about.team": {"en": "Réalisé par DJEDDI Ouael.", "ar": "أنجزه DJEDDI Ouael."},

    # ------------------------------------------------------------- technical info
    "tech.title": {"en": "Technical Information", "ar": "معلومات تقنية"},
    "tech.models_avail": {"en": "Model availability", "ar": "توفر النماذج"},
    "tech.ready": {"en": "Ready", "ar": "جاهز"},
    "tech.ckpt_missing": {"en": "checkpoint missing", "ar": "checkpoint مفقود"},
    "tech.inference_pending": {"en": "inference pending", "ar": "الاستدلال قيد الانتظار"},
    "tech.system": {"en": "System", "ar": "النظام"},
    "tech.app": {"en": "Application", "ar": "التطبيق"},
    "tech.version": {"en": "Version", "ar": "الإصدار"},
    "tech.framework": {"en": "Framework", "ar": "الإطار"},
    "tech.lang": {"en": "Interface language", "ar": "لغة الواجهة"},
    "tech.lang_val": {"en": "English / العربية", "ar": "English / العربية"},
    "tech.formats": {"en": "Supported formats", "ar": "الصيغ المدعومة"},
    "tech.maxsize": {"en": "Max upload size", "ar": "أقصى حجم للرفع"},
    "tech.classes": {"en": "Classes", "ar": "الأصناف"},
    "tech.classes_val": {
        "en": "3 (Brown Leaf Spot / Healthy / White Cochineal)",
        "ar": "3 (البقعة البنية / سليمة / القشرية البيضاء)",
    },
    "tech.pipeline_title": {"en": "Classical pipeline (SVM + LBP)", "ar": "خط المعالجة الكلاسيكي (SVM + LBP)"},
    "tech.preproc": {"en": "Preprocessing", "ar": "المعالجة الأولية"},
    "tech.preproc_val": {
        "en": "EXIF transpose → grayscale → resize 128×128 (BILINEAR)",
        "ar": "تصحيح EXIF ← تدرج رمادي ← تصغير 128×128 (BILINEAR)",
    },
    "tech.hog": {"en": "HOG", "ar": "HOG"},
    "tech.hog_val": {
        "en": "9 orientations · 8×8 px/cell · 2×2 cells/block · L2-Hys → 8,100 dims",
        "ar": "9 اتجاهات · 8×8 بكسل/خلية · 2×2 خلية/كتلة · L2-Hys ← 8100 بُعدًا",
    },
    "tech.lbp": {"en": "LBP", "ar": "LBP"},
    "tech.lbp_val": {
        "en": "Uniform, P=8, R=1 · 4×4 spatial grid · per-cell normalized → 160 dims",
        "ar": "Uniform، P=8، R=1 · شبكة 4×4 · تطبيع لكل خلية ← 160 بُعدًا",
    },
    "tech.featvec": {"en": "Feature vector", "ar": "متجه الخصائص"},
    "tech.classifier": {"en": "Classifier", "ar": "المصنف"},
    "tech.classifier_val": {
        "en": "Pipeline: StandardScaler(with_mean=False) → SVC (RBF, C=10)",
        "ar": "خط أنابيب: StandardScaler(with_mean=False) ← SVC (RBF, C=10)",
    },
    "tech.probs": {"en": "Probabilities", "ar": "الاحتمالات"},
    "tech.probs_val": {
        "en": "Not available (SVC probability=False)",
        "ar": "غير متوفرة (SVC probability=False)",
    },
    "tech.deep_title": {"en": "Deep models", "ar": "النماذج العميقة"},
    "tech.deep_body": {
        "en": "ResNet50 (supervised fine-tuned) and SimCLR (encoder + linear head) checkpoints ship in demo/models/. Inference runs live with ImageNet normalization (Resize 256 → CenterCrop 224) and returns real softmax probabilities. The abstention gate remains SVM-specific.",
        "ar": "نقطتا ResNet50 (مُحسَّن بإشراف) وSimCLR (مُرمِّز + رأس خطي) مضمّنتان في demo/models/. الاستدلال يعمل مباشرة بتطبيع ImageNet (Resize 256 ← CenterCrop 224) ويُرجع احتمالات softmax حقيقية. بوابة الامتناع خاصة بـ SVM فقط.",
    },
    "tech.classmap_title": {"en": "Class mapping (official)", "ar": "تطابق الأصناف (رسمي)"},
    "tech.idx": {"en": "idx {i}", "ar": "idx {i}"},
    "tech.abstain_title": {"en": "Abstention / reject option", "ar": "الامتناع / خيار الرفض"},
    "tech.abstain_gate": {
        "en": "ACCEPTED · UNCERTAIN · REJECTED — classification runs only on ACCEPTED",
        "ar": "مقبول · غير مؤكد · مرفوض — التصنيف يعمل فقط عند القبول",
    },
    "tech.abstain_domain": {
        "en": "1-NN distance in scaler-transformed HOG+LBP space vs 399 validation reference features",
        "ar": "مسافة أقرب جار في فضاء HOG+LBP المحول مقابل 399 خاصية مرجعية من التحقق",
    },
    "tech.abstain_ood_rej": {"en": "OOD reject threshold", "ar": "عتبة رفض OOD"},
    "tech.abstain_ood_unc": {"en": "OOD uncertain threshold", "ar": "عتبة عدم يقين OOD"},
    "tech.abstain_unc": {
        "en": "SVC decision_function margin (distance-to-boundary, not a probability)",
        "ar": "هامش decision_function لـ SVC (مسافة للحد، ليس احتمالاً)",
    },
    "tech.abstain_calib": {
        "en": "Validation split only — thresholds never tuned on test labels",
        "ar": "مجموعة التحقق فقط — العتبات لا تُضبط على ملصقات الاختبار أبدًا",
    },
    "tech.abstain_limit": {
        "en": "Reference set = validation images only; subtle OOD cases may pass — no perfect OOD detection is claimed",
        "ar": "مجموعة المرجع = صور التحقق فقط؛ حالات OOD الدقيقة قد تمر — لا ندّعي كشف OOD مثاليًا",
    },
    "tech.ood_pct_rej": {"en": "(99th pct of validation LOO distances)", "ar": "(الشريحة 99 من مسافات LOO للاتحقق)"},
    "tech.ood_pct_unc": {"en": "(95th pct)", "ar": "(الشريحة 95)"},

    # ------------------------------------------------------------- dataset match
    "match.title": {"en": "Dataset identity", "ar": "هوية البيانات"},
    "match.exact": {
        "en": "Exact dataset match — identical to a dataset image",
        "ar": "تطابق تام مع البيانات — صورة مطابقة تمامًا لعينة من Dataset",
    },
    "match.near_dup": {
        "en": "Near-duplicate — visually almost identical to a dataset image",
        "ar": "شبه مكرر — مطابق تقريبًا بصريًا لعينة من Dataset",
    },
    "match.similar": {
        "en": "Similar — close to a dataset image but not identical",
        "ar": "مشابه — قريب من عينة Dataset لكنه ليس مطابقًا",
    },
    "match.external": {
        "en": "External image — no close match in the dataset",
        "ar": "صورة خارجية — لا تطابق قريب في Dataset",
    },
    "match.unavailable": {
        "en": "Dataset index unavailable — matching disabled",
        "ar": "فهرس Dataset غير متوفر — المطابقة معطلة",
    },
    "match.split_label": {"en": "Dataset split", "ar": "تقسيم Dataset"},
    "match.class_label": {"en": "Dataset class", "ar": "صنف Dataset"},
    "match.file_label": {"en": "Dataset file", "ar": "ملف Dataset"},
    "match.dist_label": {"en": "Hash distance", "ar": "مسافة الهاش"},
    "match.note": {
        "en": "Exact/near-duplicate/similar matches allow classification; an external image (no resemblance to any dataset sample) is NOT classified.",
        "ar": "التطابقات التامة/شبه المكررة/المشابهة تسمح بالتصنيف؛ الصورة الخارجية (لا تشبه أي عينة) لا تُصنَّف.",
    },
    "match.via_md5": {"en": "byte-identical", "ar": "متطابق بايتيًا"},
    "match.external_note": {
        "en": "This image does not resemble any dataset sample — classification is blocked for all models.",
        "ar": "هذه الصورة لا تشبه أي عينة من البيانات — التصنيف محظور على جميع النماذج.",
    },
    "match.st_exact": {"en": "Exact", "ar": "تطابق تام"},
    "match.st_near_dup": {"en": "Near-dup", "ar": "شبه مكرر"},
    "match.st_similar": {"en": "Similar", "ar": "مشابه"},
    "match.st_external": {"en": "External", "ar": "خارجي"},
    "match.st_unavailable": {"en": "—", "ar": "—"},

    # ------------------------------------------------------------- pipeline steps
    "pipe.steps_title": {"en": "Pipeline steps & parameters", "ar": "خطوات المعالجة والمعلمات"},
    "pipe.step": {"en": "Step", "ar": "الخطوة"},
    "pipe.params": {"en": "Parameters", "ar": "المعلمات"},
    "pipe.step.exif": {"en": "EXIF orientation", "ar": "اتجاه EXIF"},
    "pipe.step.gray": {"en": "Grayscale", "ar": "تدرج رمادي"},
    "pipe.step.resize": {"en": "Resize", "ar": "تغيير الحجم"},
    "pipe.step.hog": {"en": "HOG descriptor", "ar": "واصف HOG"},
    "pipe.step.lbp": {"en": "Spatial LBP (E2)", "ar": "LBP مكاني (E2)"},
    "pipe.step.scaler": {"en": "StandardScaler → SVC", "ar": "StandardScaler ثم SVC"},
    "pipe.p.exif": {"en": "ImageOps.exif_transpose — honors camera rotation metadata", "ar": "ImageOps.exif_transpose — يحترم بيانات دوران الكاميرا"},
    "pipe.p.gray": {"en": "PIL convert('L') — luminance only", "ar": "PIL convert('L') — السطوع فقط"},
    "pipe.p.resize": {"en": "128×128 px · BILINEAR interpolation · uint8", "ar": "128×128 بكسل · استيفاء BILINEAR · uint8"},
    "pipe.p.hog": {"en": "9 orientations · 8×8 px cells · 2×2 blocks · L2-Hys norm → 8,100 dims", "ar": "9 اتجاهات · خلايا 8×8 · كتل 2×2 · معيار L2-Hys ← 8,100 بُعد"},
    "pipe.p.lbp": {"en": "uniform LBP P=8 R=1 · 4×4 grid · 10 bins/cell → 160 dims", "ar": "LBP منتظم P=8 R=1 · شبكة 4×4 · 10 خانات/خلية ← 160 بُعد"},
    "pipe.p.scaler": {"en": "zero-mean / unit-variance scaling → SVC RBF C=10 (probability=False)", "ar": "توحيد متوسط صفري / تباين وحدة ← SVC RBF C=10 (probability=False)"},
    "pipe.output": {"en": "Feature vector: 8,260 dims (HOG 8,100 + LBP 160)", "ar": "متجه الخصائص: 8,260 بُعد (HOG 8,100 + LBP 160)"},

    # ------------------------------------------------------------- detection layout
    "detection.flow_title": {"en": "Inference pipeline", "ar": "خط الاستدلال"},
    "detection.how_title": {"en": "How it works", "ar": "كيف يعمل"},
    "detection.how_gate": {
        "en": "Validation gate first — invalid, blank, too-small or out-of-domain images are rejected before any classification.",
        "ar": "بوابة التحقق أولًا — الصور التالفة أو الفارغة أو الصغيرة جدًا أو خارج النطاق تُرفض قبل أي تصنيف.",
    },
    "detection.how_match": {
        "en": "Dataset matching flags exact / near-duplicate / similar images and identifies the official split — informational only.",
        "ar": "مطابقة Dataset تُعلّم الصور المطابقة تمامًا أو شبه المكررة أو المشابهة وتحدد التقسيم الرسمي — إعلامية فقط.",
    },
    "detection.how_pred": {
        "en": "SVM + LBP inference on 8,260 handcrafted features — decision margin shown, never a fake probability.",
        "ar": "استدلال SVM + LBP على 8,260 خاصية مُهندَسة — يُعرض هامش القرار، وليس احتمالًا مزيفًا أبدًا.",
    },
    "detection.img_info": {"en": "{w} × {h} px · {fmt}", "ar": "{w} × {h} بكسل · {fmt}"},
    "detection.analyze_hint": {
        "en": "The gate runs first — the classifier only sees images that pass validation.",
        "ar": "تعمل البوابة أولًا — لا يرى المصنّف إلا الصور التي تجتاز التحقق.",
    },

    # ------------------------------------------------------------- model status card
    "status.ready": {"en": "Ready", "ar": "جاهز"},
    "status.missing": {"en": "Checkpoint missing", "ar": "checkpoint مفقود"},

    # ------------------------------------------------------------- batch
    "nav.batch": {"en": "Batch Analysis", "ar": "التحليل الدفعي"},
    "nav.history": {"en": "History", "ar": "السجل"},
    "batch.title": {"en": "Batch Analysis", "ar": "التحليل الدفعي"},
    "batch.subtitle": {
        "en": "Analyze multiple leaf images at once — each validated independently.",
        "ar": "حلّل عدة صور أوراق دفعة واحدة — كل صورة تُتحقق بشكل مستقل.",
    },
    "batch.upload": {
        "en": "Upload images (JPG, JPEG, PNG — multiple allowed)",
        "ar": "ارفع الصور (JPG أو JPEG أو PNG — عدة ملفات مسموحة)",
    },
    "batch.uploader_help": {
        "en": "Max 10 MB per file · up to 30 files per batch",
        "ar": "بحد أقصى 10 ميغا لكل ملف · حتى 30 ملفًا لكل دفعة",
    },
    "batch.empty": {
        "en": "Upload one or more images above, then run the batch analysis. Invalid files are skipped without blocking the others.",
        "ar": "ارفع صورة أو أكثر أعلاه ثم شغّل التحليل الدفعي. الملفات غير الصالحة تُتخطى دون إيقاف البقية.",
    },
    "batch.run": {"en": "Analyze all images", "ar": "حلّل كل الصور"},
    "batch.running": {"en": "Analyzing {i}/{n}: {name}…", "ar": "جارٍ تحليل {i}/{n}: {name}…"},
    "batch.done": {"en": "Done — {ok}/{n} analyzed", "ar": "اكتمل — تم تحليل {ok}/{n}"},
    "batch.results": {"en": "Results", "ar": "النتائج"},
    "batch.col_file": {"en": "File", "ar": "الملف"},
    "batch.col_match": {"en": "Dataset match", "ar": "مطابقة البيانات"},
    "batch.col_gate": {"en": "Gate", "ar": "البوابة"},
    "batch.col_pred": {"en": "Prediction", "ar": "التنبؤ"},
    "batch.col_time": {"en": "Time (ms)", "ar": "الزمن (ms)"},
    "batch.col_reason": {"en": "Reason / notes", "ar": "السبب / ملاحظات"},
    "batch.filter": {"en": "Filter by status", "ar": "تصفية حسب الحالة"},
    "batch.export": {"en": "Export results CSV", "ar": "تصدير نتائج CSV"},
    "batch.skipped": {
        "en": "{n} file(s) skipped (too large, unreadable or unsupported).",
        "ar": "تم تخطي {n} ملفًا (كبير جدًا أو غير مقروء أو غير مدعوم).",
    },
    "batch.too_many": {
        "en": "Batch limited to the first 30 files — {n} were uploaded.",
        "ar": "الدفعة محدودة بأول 30 ملفًا — تم رفع {n}.",
    },
    "batch.status_all": {"en": "All statuses", "ar": "كل الحالات"},

    # ------------------------------------------------------------- history
    "hist.title": {"en": "Analysis History", "ar": "سجل التحليل"},
    "hist.subtitle": {
        "en": "Persistent record of every analysis run in this app (stored locally in SQLite).",
        "ar": "سجل دائم لكل تحليل نُفِّذ في هذا التطبيق (محفوظ محليًا في SQLite).",
    },
    "hist.empty": {
        "en": "No analyses recorded yet — run an analysis on the Detection or Batch page.",
        "ar": "لا توجد تحليلات مسجلة بعد — نفّذ تحليلًا في صفحة الكشف أو الدفعة.",
    },
    "hist.count": {"en": "{n} analyses recorded", "ar": "{n} تحليل مسجل"},
    "hist.col_ts": {"en": "Date (UTC)", "ar": "التاريخ (UTC)"},
    "hist.col_file": {"en": "File", "ar": "الملف"},
    "hist.col_model": {"en": "Model", "ar": "النموذج"},
    "hist.col_gate": {"en": "Gate", "ar": "البوابة"},
    "hist.col_pred": {"en": "Prediction", "ar": "التنبؤ"},
    "hist.col_match": {"en": "Dataset match", "ar": "مطابقة البيانات"},
    "hist.col_time": {"en": "Time (ms)", "ar": "الزمن (ms)"},
    "hist.col_source": {"en": "Source", "ar": "المصدر"},
    "hist.col_reasons": {"en": "Reasons", "ar": "الأسباب"},
    "hist.src_single": {"en": "single", "ar": "فردي"},
    "hist.src_batch": {"en": "batch", "ar": "دفعي"},
    "hist.src_comparison": {"en": "comparison", "ar": "مقارنة"},
    "hist.select_hint": {
        "en": "Select rows to delete them, or clear the whole history.",
        "ar": "حدّد الصفوف لحذفها أو امسح السجل بالكامل.",
    },
    "hist.delete_selected": {"en": "Delete selected", "ar": "احذف المحدد"},
    "hist.clear_all": {"en": "Clear all history", "ar": "امسح كل السجل"},
    "hist.deleted": {
        "en": "{n} entrie(s) supprimée(s).",
        "ar": "تم حذف {n} إدخال(ات).",
    },
    "hist.cleared": {
        "en": "Historique vidé ({n} entrées supprimées).",
        "ar": "تم تفريغ السجل ({n} إدخال حُذف).",
    },
    "hist.exported": {
        "en": "Export CSV téléchargé.",
        "ar": "تم تنزيل تصدير CSV.",
    },
    "hist.recorded": {
        "en": "Analyse enregistrée dans l'historique.",
        "ar": "تم تسجيل التحليل في السجل.",
    },

    # ------------------------------------------------------------- sidebar
    "side.tagline": {
        "en": "Intelligent Date Palm Leaf Disease Recognition",
        "ar": "التعرف الذكي على أمراض أوراق النخيل",
    },

    # ------------------------------------------------------------- monitoring (home)
    "mon.system_status": {"en": "System status", "ar": "حالة النظام"},
    "mon.operational": {"en": "Operational", "ar": "يعمل"},
    "mon.degraded": {"en": "Degraded", "ar": "متدهور"},
    "mon.down": {"en": "Down", "ar": "متوقف"},
    "mon.models_online": {"en": "Models online", "ar": "النماذج النشطة"},
    "mon.session_analyses": {"en": "Session analyses", "ar": "تحليلات الجلسة"},
    "mon.best_acc": {"en": "Best test accuracy", "ar": "أفضل دقة اختبار"},
    "mon.health_title": {"en": "Model health", "ar": "صحة النماذج"},
    "mon.pipeline_title": {"en": "Validation pipeline", "ar": "خط التحقق"},
    "mon.activity_title": {"en": "Live session activity", "ar": "نشاط الجلسة المباشر"},
    "mon.alerts_title": {"en": "Alerts", "ar": "التنبيهات"},
    "mon.live_note": {
        "en": "Live monitoring — this panel refreshes automatically every 5 seconds.",
        "ar": "مراقبة مباشرة — يتحدث هذا القسم تلقائيًا كل 5 ثوانٍ.",
    },
    "mon.last_prediction": {"en": "Last prediction", "ar": "آخر تنبؤ"},
    "mon.none_yet": {
        "en": "No analysis run yet in this session — go to Disease Detection to test the system.",
        "ar": "لم يُجرَ أي تحليل في هذه الجلسة بعد — انتقل إلى كشف الأمراض لاختبار النظام.",
    },
    "mon.gate_outcomes": {"en": "Gate outcomes", "ar": "نتائج البوابة"},
    "mon.class_dist": {"en": "Predicted class distribution (this session)", "ar": "توزيع الأصناف المتنبأة (هذه الجلسة)"},
    "mon.accepted": {"en": "Accepted", "ar": "مقبول"},
    "mon.uncertain": {"en": "Uncertain", "ar": "غير مؤكد"},
    "mon.rejected": {"en": "Rejected", "ar": "مرفوض"},
    "mon.latency": {"en": "Last latency", "ar": "آخر زمن استدلال"},
    "mon.test_acc": {"en": "Test accuracy", "ar": "دقة الاختبار"},
    "mon.test_f1": {"en": "Macro F1", "ar": "F1 الكلي"},
    "mon.ckpt": {"en": "Checkpoint", "ar": "Checkpoint"},
    "mon.present": {"en": "present", "ar": "موجود"},
    "mon.absent": {"en": "missing", "ar": "مفقود"},
    "mon.calib": {"en": "Abstention calibration", "ar": "معايرة الامتناع"},
    "mon.ref_set": {"en": "Reference set", "ar": "مجموعة المرجع"},
    "mon.ref_set_val": {"en": "{n} validation images", "ar": "{n} صورة تحقق"},
    "mon.thresholds": {"en": "Thresholds", "ar": "العتبات"},
    "mon.split_file": {"en": "Official split JSON", "ar": "ملف التقسيم الرسمي"},
    "mon.test_outputs": {"en": "Test evaluation outputs", "ar": "مخرجات تقييم الاختبار"},
    "mon.embeddings": {"en": "Feature embeddings", "ar": "تضمينات الخصائص"},
    "mon.emb_count": {"en": "{n}/3 models analyzed", "ar": "تم تحليل {n}/3 نماذج"},
    "mon.alert_missing_ckpt": {
        "en": "A model checkpoint is missing from demo/models/ — that model's live inference is disabled.",
        "ar": "إحدى نقاط التحقق مفقودة من demo/models/ — استدلال ذلك النموذج المباشر معطّل.",
    },
    "mon.alert_missing_calib": {
        "en": "Abstention calibration artifact missing — run demo/tools/build_calibration.py.",
        "ar": "ملف معايرة الامتناع مفقود — شغّل demo/tools/build_calibration.py.",
    },
    "mon.alert_no_activity": {
        "en": "No live inference has run yet this session.",
        "ar": "لم يُنفَّذ أي استدلال مباشر بعد في هذه الجلسة.",
    },
    "mon.all_ok": {"en": "All monitored artifacts are present.", "ar": "جميع الملفات المراقبة موجودة."},
    "mon.model_metrics_pending": {
        "en": "metrics pending",
        "ar": "المقاييس قيد الانتظار",
    },

    # ------------------------------------------------------------- dataset extras
    "dataset.integrity": {"en": "File integrity & formats", "ar": "سلامة الملفات والتنسيقات"},
    "dataset.formats": {"en": "Formats", "ar": "التنسيقات"},
    "dataset.color_modes": {"en": "Color modes", "ar": "أنماط الألوان"},
    "dataset.corrupted": {"en": "Corrupted images", "ar": "صور تالفة"},
    "dataset.dims_title": {"en": "Image dimensions", "ar": "أبعاد الصور"},
    "dataset.dims_note": {
        "en": "Computed from the perceptual-hash index of the raw ZIP archive ({n} files).",
        "ar": "محسوبة من فهرس التجزئة الإدراكية لأرشيف ZIP الخام ({n} ملفًا).",
    },
    "dataset.gallery": {"en": "Representative samples", "ar": "عينات تمثيلية"},
    "dataset.gallery_note": {
        "en": "Real images extracted from the dataset archive — one set per class.",
        "ar": "صور حقيقية مستخرجة من أرشيف Dataset — مجموعة لكل فئة.",
    },
    "dataset.filter": {"en": "Filter", "ar": "تصفية"},
    "dataset.filter_class": {"en": "Class", "ar": "الفئة"},
    "dataset.filter_split": {"en": "Split", "ar": "التقسيم"},
    "dataset.filter_all": {"en": "All", "ar": "الكل"},
    "dataset.filter_result": {"en": "{cls} · {split}: {n} images", "ar": "{cls} · {split}: {n} صورة"},
    "dataset.index_note": {
        "en": "The hash index covers {n} raw archive entries (including the {d} duplicates later removed); the official clean split contains {c} images.",
        "ar": "يغطي فهرس التجزئة {n} مدخلًا خامًا (بما فيها {d} تكرارًا أزيل لاحقًا)؛ يحتوي التقسيم النظيف الرسمي على {c} صورة.",
    },

    # ------------------------------------------------------------- features extras
    "features.scree_title": {"en": "PCA explained variance (scree plot)", "ar": "التباين المُفسَّر PCA (منحنى Scree)"},
    "features.scree_caption": {
        "en": "Real PCA eigenvalues from the feature-analysis outputs. The elbow indicates how many components carry most of the variance.",
        "ar": "قيم PCA الحقيقية من مخرجات تحليل الخصائص. نقطة الانعطاف تُظهر عدد المكونات الحاملة لمعظم التباين.",
    },
    "features.explain_title": {"en": "How to read these visualizations", "ar": "كيفية قراءة هذه التصورات"},
    "features.explain_pca_q": {"en": "What: each point is one validation image projected onto the first two principal components of its feature vector.", "ar": "ماذا: كل نقطة تمثل صورة تحقق واحدة مُسقطة على أول مكوّنين رئيسيين من متجه خصائصها."},
    "features.explain_pca_h": {"en": "How: PCA finds orthogonal directions of maximum variance; PC1/PC2 are the two strongest.", "ar": "كيف: PCA يجد اتجاهات متعامدة ذات أقصى تباين؛ PC1/PC2 هما الأقوى."},
    "features.explain_pca_o": {"en": "Observe: class clusters, outliers, and whether classes are linearly separable in feature space.", "ar": "ماذا نلاحظ: تجمعات الفئات، القيم الشاذة، وقابلية الفصل الخطي."},
    "features.explain_pca_l": {"en": "Limits: only 2 of thousands of dimensions are shown; distances are distorted by the projection.", "ar": "الحدود: يُعرض بُعدان فقط من آلاف الأبعاد؛ المسافات مُشوَّهة بالإسقاط."},
    "features.explain_tsne_q": {"en": "What: t-SNE embeds high-dimensional features into 2D preserving local neighbourhoods.", "ar": "ماذا: t-SNE يُسقط الخصائص عالية الأبعاد إلى بُعدين مع الحفاظ على الجوار المحلي."},
    "features.explain_tsne_h": {"en": "How: a stochastic neighbour-embedding algorithm; global distances are NOT meaningful.", "ar": "كيف: خوارزمية تضمين عشوائية للجيران؛ المسافات العامة غير ذات معنى."},
    "features.explain_tsne_l": {"en": "Limits: cluster sizes/gaps can be misleading; re-running with another seed changes the layout.", "ar": "الحدود: أحجام الفجوات بين التجمعات قد تكون مضللة؛ البذرة المختلفة تغيّر التخطيط."},
    "features.silhouette_note": {
        "en": "Silhouette (PCA-10) measures cluster cohesion vs separation; higher is better, near 0 means overlapping classes.",
        "ar": "معامل Silhouette (PCA-10) يقيس تماسك التجمعات مقابل انفصالها؛ الأعلى أفضل، وقرب 0 يعني تداخل الفئات.",
    },

    # ------------------------------------------------------------- performance extras
    "perf.report_title": {"en": "Classification reports (test split)", "ar": "تقارير التصنيف (مجموعة الاختبار)"},
    "perf.report_caption": {
        "en": "Real per-class precision / recall / F1 from the test evaluation outputs.",
        "ar": "دقة / استرجاع / F1 حقيقية لكل فئة من مخرجات تقييم الاختبار.",
    },
    "perf.margin_title": {"en": "SVM decision function (margin analysis)", "ar": "دالة القرار SVM (تحليل الهامش)"},
    "perf.margin_body": {
        "en": "The SVM uses OvR decision values (no Platt scaling). The gate thresholds below come from the **validation** margin distribution only — never tuned on test data. A large margin means the sample is far from the decision boundary; it is a distance score, **not a probability**.",
        "ar": "يستخدم SVM قيم قرار OvR (بدون تحجيم Platt). عتبات البوابة أدناه مأخوذة من توزيع هوامش **التحقق** فقط — لم تُضبَط على بيانات الاختبار. الهامش الكبير يعني أن العينة بعيدة عن حد القرار؛ وهو درجة مسافة **وليست احتمالًا**.",
    },
    "perf.margin_reject": {"en": "Reject below margin", "ar": "رفض تحت الهامش"},
    "perf.margin_uncertain": {"en": "Uncertain below margin", "ar": "غير مؤكد تحت الهامش"},

    # ------------------------------------------------------------- ensemble extras
    "ens.agree_title": {"en": "Base-model agreement analysis", "ar": "تحليل اتفاق النماذج الأساسية"},
    "ens.agree_caption": {
        "en": "Agreement = fraction of the 3 base models voting for the winning class (from voting_hard_predictions.csv, test split).",
        "ar": "الاتفاق = نسبة النماذج الأساسية الثلاثة المصوِّتة للفئة الفائزة (من voting_hard_predictions.csv، مجموعة الاختبار).",
    },
    "ens.agree_unanimous": {"en": "Unanimous (3/3)", "ar": "إجماع (3/3)"},
    "ens.agree_split": {"en": "Split vote (≤2/3)", "ar": "تصويت منقسم (≤2/3)"},
    "ens.agree_acc_unanimous": {"en": "Accuracy when unanimous", "ar": "الدقة عند الإجماع"},
    "ens.agree_acc_split": {"en": "Accuracy when split", "ar": "الدقة عند الانقسام"},
    "ens.agree_chart": {"en": "Agreement distribution", "ar": "توزيع الاتفاق"},
    "ens.agree_n": {"en": "{n} test samples", "ar": "{n} عينة اختبار"},

    # ------------------------------------------------------------- errors extras
    "errors.overlap_title": {"en": "Cross-model error overlap", "ar": "تداخل الأخطاء بين النماذج"},
    "errors.overlap_caption": {
        "en": "How many validation samples each model misclassified, and how many models failed on the same sample. Alignment verified via sample_id (not row position).",
        "ar": "كم عينة تحقق أخطأ فيها كل نموذج، وكم نموذجًا أخفق على العينة نفسها. التوافق مُتحقق عبر sample_id (وليس موضع الصف).",
    },
    "errors.overlap_chart": {"en": "Samples misclassified by k models", "ar": "عينات أخطأ فيها k نموذجًا"},
    "errors.overlap_models": {"en": "Models failing per sample", "ar": "عدد النماذج المخطئة لكل عينة"},
    "errors.overlap_note": {
        "en": "Validation split only — test predictions exist per model but per-sample alignment across all models is not exported.",
        "ar": "مجموعة التحقق فقط — تنبؤات الاختبار موجودة لكل نموذج لكن التوافق لكل عينة عبر كل النماذج غير مُصدَّر.",
    },

    # ------------------------------------------------------------- transparency page
    "nav.transparency": {"en": "Transparency", "ar": "الشفافية"},
    "transp.title": {"en": "Research Transparency & Limitations", "ar": "الشفافية البحثية والقيود"},
    "transp.subtitle": {
        "en": "Verified facts vs assumptions vs unavailable information — the honest state of this research platform.",
        "ar": "حقائق مُتحقق منها مقابل افتراضات مقابل معلومات غير متاحة — الحالة الصادقة لهذه المنصة البحثية.",
    },
    "transp.dataset_title": {"en": "1. Dataset", "ar": "1. مجموعة البيانات"},
    "transp.dataset_body": {
        "en": "Biskra Date Palm Leaf Image Dataset (Mendeley Data, doi:10.17632/87p453bmkc). 2,902 raw images → 2,472 clean after removing 231 duplicate copies and 12 RGBA PNGs. Classes: Brown Leaf Spot (950), Healthy (801), White Cochineal (721). Single region (Biskra, Algeria), single collection period — geographic and seasonal bias is expected.",
        "ar": "مجموعة صور أوراق نخيل بلدة بسكرة (Mendeley Data، doi:10.17632/87p453bmkc). 2,902 صورة خام → 2,472 نظيفة بعد إزالة 231 نسخة مكررة و12 PNG RGBA. الفئات: البقعة البنية (950)، سليمة (801)، القشرية البيضاء (721). منطقة واحدة (بسكرة، الجزائر) وفترة جمع واحدة — يُتوقع انحياز جغرافي وموسمي.",
    },
    "transp.split_title": {"en": "2. Split methodology", "ar": "2. منهجية التقسيم"},
    "transp.split_body": {
        "en": "Official file split_70_15_15_seed42.json: train 1,861 / validation 399 / test 399 (70/15/15, seed 42). Splits were fixed before this platform was built; all abstention-gate thresholds were calibrated on validation data only — test data was never used for tuning.",
        "ar": "الملف الرسمي split_70_15_15_seed42.json: تدريب 1,861 / تحقق 399 / اختبار 399 (70/15/15، بذرة 42). التقسيمات ثابتة قبل بناء هذه المنصة؛ جميع عتبات بوابة الامتناع ضُبطت على بيانات التحقق فقط — لم تُستخدم بيانات الاختبار للضبط أبدًا.",
    },
    "transp.leakage_title": {"en": "3. Data leakage risks", "ar": "3. مخاطر تسرب البيانات"},
    "transp.leakage_body": {
        "en": "Duplicates were removed before splitting, but near-duplicates (same leaf, different crop/lighting) may remain — documented in dataset_final_report.json. Deep-learning results (99.5%) are suspiciously high for 3-class leaf classification and may partly reflect residual train/test similarity. Treat those numbers as upper bounds.",
        "ar": "أزيلت التكرارات قبل التقسيم، لكن شبه-التكرارات (الورقة نفسها بقص/إضاءة مختلفة) قد تبقى — موثقة في dataset_final_report.json. نتائج التعلم العميق (99.5%) مرتفعة بشكل مريب لتصنيف 3 فئات وقد تعكس جزئيًا تشابهًا متبقيًا بين صور التدريب والاختبار. اعتبر هذه الأرقام حدودًا عليا.",
    },
    "transp.models_title": {"en": "4. Models & checkpoints", "ar": "4. النماذج ونقاط التحقق"},
    "transp.models_body": {
        "en": "All three models ship runnable checkpoints: SVM + LBP/HOG (8,260-dim handcrafted features, RBF C=10) plus ResNet50 and SimCLR (ResNet50 encoder, 2048-d → 3 classes) fine-tuned on the official split. Deep models return real softmax probabilities; the abstention gate remains SVM-specific.",
        "ar": "النماذج الثلاثة تتضمن نقاط تحقق قابلة للتشغيل: SVM + LBP/HOG (خصائص مُهندَسة 8,260 بُعدًا، RBF C=10) إضافة إلى ResNet50 وSimCLR (مُرمِّز ResNet50، 2048 بُعدًا ← 3 أصناف) مُحسَّنان على التقسيم الرسمي. النماذج العميقة تُرجع احتمالات softmax حقيقية؛ بوابة الامتناع خاصة بـ SVM.",
    },
    "transp.preproc_title": {"en": "5. Preprocessing & features", "ar": "5. المعالجة المسبقة والخصائص"},
    "transp.preproc_body": {
        "en": "Pipeline: EXIF transpose → grayscale → resize 128×128 (BILINEAR) → HOG (8,100 dims) + spatial LBP (160 dims) = 8,260 features → StandardScaler → SVC. Identical at train and inference time (verified in src/preprocessing.py).",
        "ar": "خط المعالجة: تدوير EXIF ← تدرج رمادي ← تصغير 128×128 (BILINEAR) ← HOG (8,100 بُعد) + LBP مكاني (160 بُعدًا) = 8,260 خاصية ← StandardScaler ← SVC. متطابق في التدريب والاستدلال (مُتحقق في src/preprocessing.py).",
    },
    "transp.ensemble_title": {"en": "6. Ensembles", "ar": "6. التجميعات"},
    "transp.ensemble_body": {
        "en": "Hard Voting (majority of 3 base models) and Stacking (logistic regression over base predictions) were evaluated offline on the test split. Base checkpoints (SVM, ResNet50, SimCLR) are in demo/models/, so live inference for all three is available on the Analyse page.",
        "ar": "التصويت الصلب (أغلبية 3 نماذج أساسية) والتكديس (انحدار لوجستي فوق تنبؤات الأساس) قُيِّما دون اتصال على مجموعة الاختبار. نقاط النماذج الأساسية (SVM، ResNet50، SimCLR) موجودة في demo/models/ لذا الاستدلال المباشر متاح للنماذج الثلاثة في صفحة التحليل.",
    },
    "transp.ood_title": {"en": "7. OOD detection & abstention limits", "ar": "7. حدود كشف OOD والامتناع"},
    "transp.ood_body": {
        "en": "All models pass a shared domain gate: file validity, image quality (resolution, non-blank), and kNN distance in HOG+LBP space against 399 validation reference vectors. Images outside the domain are rejected before any classifier runs. The SVM additionally uses decision-function margins; deep models rely on the domain gate plus their softmax outputs. Separately, the perceptual dataset match blocks classification entirely when an image resembles no dataset sample ('external').",
        "ar": "كل النماذج تمر عبر بوابة مجال مشتركة: صلاحية الملف، جودة الصورة (الدقة، عدم الفراغ)، ومسافة kNN في فضاء HOG+LBP مقابل 399 متجه مرجعي من التحقق. الصور خارج المجال تُرفض قبل تشغيل أي مصنّف. يضيف SVM هوامش دالة القرار؛ تعتمد النماذج العميقة على بوابة المجال ومخرجات softmax. وبشكل منفصل، تمنع مطابقة dataset الإدراكية التصنيف كليًا عندما لا تشبه الصورة أي عينة ('خارجي').",
    },
    "transp.repro_title": {"en": "8. Reproducibility", "ar": "8. إعادة الإنتاج"},
    "transp.repro_body": {
        "en": "Deterministic: fixed split (seed 42), fixed pipeline, cached artefacts (models/, calibration, dataset index). All three model checkpoints ship in demo/models/ — live inference is reproducible here. Dataset images themselves are hosted on Google Drive / Mendeley, not in the repo. Dataset index SHA-256 recorded in models/dataset_index.npz.",
        "ar": "حتمي: تقسيم ثابت (بذرة 42)، خط معالجة ثابت، قطع مخزنة مؤقتًا (models/، المعايرة، فهرس dataset). نقاط النماذج الثلاثة موجودة في demo/models/ — الاستدلال المباشر قابل لإعادة الإنتاج هنا. صور dataset نفسها مستضافة على Google Drive / Mendeley وليست في المستودع. بصمة SHA-256 للفهرس مسجلة في models/dataset_index.npz.",
    },
    "transp.facts_title": {"en": "Verified vs assumed vs unavailable", "ar": "مُتحقق مقابل مفترض مقابل غير متاح"},
    "transp.facts_verified": {"en": "Verified", "ar": "مُتحقق"},
    "transp.facts_assumed": {"en": "Assumed / approximate", "ar": "مفترض / تقريبي"},
    "transp.facts_unavailable": {"en": "Unavailable", "ar": "غير متاح"},
}


def lang() -> str:
    """Current UI language ("fr" default | "en" | "ar")."""
    v = st.session_state.get(LANG_KEY)
    if v == "English":
        return "en"
    if v == "العربية":
        return "ar"
    return "fr"  # default: French


def is_rtl() -> bool:
    return lang() == "ar"


def t(key: str, **fmt) -> str:
    """Translate a key; ``{param}`` placeholders are interpolated."""
    l = lang()
    if l == "fr" and key in FR:
        s = FR[key]
        if isinstance(s, str) and fmt:
            try:
                s = s.format(**fmt)
            except Exception:
                pass
        return s
    entry = STR.get(key)
    if entry is None:
        return key
    s = entry.get(l) or entry.get("en") or key
    if fmt:
        try:
            s = s.format(**fmt)
        except Exception:
            pass
    return s


def tr_map(key: str) -> dict:
    """Return the localized {value: label} dict for mapping lookups."""
    l = lang()
    if l == "fr" and key in FR and isinstance(FR[key], dict):
        return FR[key]
    entry = STR.get(key, {})
    return entry.get(l) or entry.get("en") or {}


def class_name(idx: int) -> str:
    return t(f"class.{idx}")


def class_desc(idx: int) -> str:
    return t(f"class.{idx}.desc")


def model_display(key: str) -> str:
    return tr_map("perf.model_names").get(key, key)
