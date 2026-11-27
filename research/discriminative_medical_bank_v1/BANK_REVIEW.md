# Discriminative Medical Knowledge Bank v1 (BTMRI): Review

The bank is frozen. It was built for M6, before any M6 training.

- **Bank file:** `SELECTED_KNOWLEDGE.json`. Its SHA256 is in `BANK_MANIFEST.json`.
- **Class map:** 0 glioma tumor, 1 meningioma tumor, 2 pituitary tumor, 3 normal brain. This comes from `pe_common.CLASSNAMES`, which the split loader validates against every row's label.
- **Size:** 24 descriptions, 6 per class. Only the `description` field is encoded; every other field is metadata.
- **Validation status:** the descriptions are supported by literature and were self-reviewed by the authoring model. They have **not** been validated by a clinical expert.

## 1. Lessons from the reference bank

The reference bank is `research/dual_teacher_ccpl_v1/SELECTED_KNOWLEDGE.json`, sha `c254234c…`. It was read only and not modified.

| Observation on the old 24 diagnostic descriptions | Consequence for v1 |
|---|---|
| Every sentence starts with "Brain MRI may depict…", so about a third of each embedding is shared boilerplate that pulls the class means together. | Boilerplate removed. Hedging is kept only where it carries meaning ("often", "may", "sometimes", "when contrast is given"). |
| Several entries are bare labels, for example "heterogeneous tumor signal when present" or "variable enhancement". These are vague and shared across tumor classes. | Every glioma morphology statement is tied to anatomy, for example a hemispheric mass with an irregular rim and a necrotic core. |
| Useful localisation existed: intra-axial, dural base, sellar centre, CSF cleft, chiasm. | These were kept as concepts, rewritten with concrete visual landmarks. |
| The "normal" entries were almost all negations ("no visible mass effect", "without visible compression"). They are near-paraphrases of each other and imply that absence of mass effect means normal. | The new normal entries describe positive, observable anatomy: midline position, sulcal pattern, ventricles, grey-white boundary, sellar gland and brain surface. Each records that its absence-of-lesion inference is not proof. |
| The entries were organised per disease, not per competing pair. Three of the six glioma entries described infiltration or margins. | Built differential-first. `DIFFERENTIAL_DIAGNOSIS_MATRIX.csv` covers all 6 pairs, and every entry names its competing classes and axis. |
| Evidence was general (NCI patient pages) and did not support the specific imaging claims. | Every entry cites a source read in this session that supports the specific imaging feature. |

## 2. Cross-class review

**Glioma (6).** The six entries cover:
- lesion centre (intra-axial, hemispheric white matter, often frontal or temporal);
- boundary (often ill-defined);
- grey matter persisting around the lesion with gyral expansion, the intra-axial sign;
- corpus-callosum crossing;
- irregular rim with central necrosis;
- relatively mild mass effect for its size.

Each entry is a distinct axis, and none restates another.
- **Overlap:** the rim and necrosis pattern is high-grade and also occurs in metastases.
- **Hedging:** circumscribed IDH-mutant tumours exist, so the margin entry says "often".

**Meningioma (6).** The six entries cover:
- broad dural base;
- CSF and vessel cleft;
- inward cortical displacement with a widened subarachnoid space;
- circumscribed, homogeneous appearance;
- dural tail;
- typical sites (convexity, falx, sphenoid wing) with bone thickening.

Overlaps with other classes:
- Suprasellar and parasellar meningiomas overlap the sellar region. This is recorded in the location and cavernous-sinus entries.
- A circumscribed, homogeneous appearance is shared with macroadenomas.
- The dural tail is non-specific and depends on contrast.

**Pituitary (6).** The six entries cover:
- sellar centre;
- sellar expansion and floor remodeling;
- suprasellar waisting;
- chiasm elevation;
- cavernous-sinus extension;
- a small focal lesion inside the gland.

The last entry keeps the bank from assuming that every pituitary-label image shows a macroadenoma. No histological or hormonal subtype is assumed.

**Normal brain (6).** The six entries cover:
- midline symmetry;
- sulcal pattern;
- ventricles;
- grey-white continuity;
- a small gland in an unexpanded sella;
- a smooth brain surface without a dural mass.

Each normal entry is a direct counterpart of one tumor-class discriminator, as shown in the matrix. Two entries (grey-white continuity and smooth surface) rest on inference from documented lesion signs, not on a source that describes normal anatomy. Their `limitations` field says so.

**Name-free check.** No encoded description contains glioma, glioblastoma, astrocytoma, oligodendroglioma, meningioma, adenoma, tumor/tumour, cancer, "pituitary tumor" or "normal brain". Anatomical terms such as pituitary gland, sella and dura are allowed. Length is 16–23 words, and there are no duplicates.

**Single-class check.** Every encoded sentence describes only its target class. Competing classes appear only in the metadata.

## 3. Known limitations

- BTMRI images are single 2D slices. Plane, sequence and contrast are not recorded per image. Many features (sellar anatomy, corpus callosum, dural tail) are visible only on some slices, planes or sequences. Each entry records this in `sequence_or_view_dependencies`.
- Three entries refer to contrast or enhancement and are qualified accordingly: the meningioma homogeneity entry, the dural tail and the glioma rim.
- Radiopaedia pages could not be read programmatically because of a terms-of-use gate, so they were not used. Two sources (Radiology Masterclass and StatPearls) are CT-based or clinical. They are used only for anatomical mass-effect signs, which do not depend on modality.
- The descriptions were not selected or tuned on any training accuracy, prediction error, VAL or TEST information.

## 4. References (all read in this session)

1. Watts J, Box G, Galvin A, Brotchie P, Trost N, Sutherland T. *Magnetic resonance imaging of meningiomas: a pictorial review.* Insights Imaging 2014;5:113–122. https://pmc.ncbi.nlm.nih.gov/articles/PMC3948902/
2. Evanson J. *Radiology of the Pituitary.* Endotext (NBK279161), updated 2023-09-14. https://www.ncbi.nlm.nih.gov/books/NBK279161/
3. Smithuis R, Montanera W. *Systematic Approach to Brain Tumors.* The Radiology Assistant. https://radiologyassistant.nl/neuroradiology/brain-tumor/systematic-approach
4. Bulakbaşı N, Paksoy Y. *Advanced imaging in adult diffusely infiltrating low-grade gliomas.* Insights Imaging 2019;10:122. https://pmc.ncbi.nlm.nih.gov/articles/PMC6920302/
5. Kostecki K, De Jesus O, Pearson-Shaver AL. *Subfalcine Herniation.* StatPearls (NBK536946). https://www.ncbi.nlm.nih.gov/books/NBK536946/
6. Radiology Masterclass. *Acute CT Brain — Mass effect.* https://www.radiologymasterclass.co.uk/tutorials/ct/ct_acute_brain/ct_brain_mass_effect
