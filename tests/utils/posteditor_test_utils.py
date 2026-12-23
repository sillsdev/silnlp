from machine.corpora import ScriptureRef

VERSE_1 = "The book of the genealogy of Jesus Christ, the son of David, the son of Abraham."
VERSE_2 = (
    "Abraham was the father of Isaac, and Isaac the father of Jacob, and Jacob the father of Judah and his brothers,"
)
VERSE_3 = (
    "and Judah the father of Perez and Zerah by Tamar, and Perez the father of Hezron, and Hezron the father of Ram,"
)
SCRIPTURE_REFS = [ScriptureRef.parse("MAT 1:1"), ScriptureRef.parse("MAT 1:2"), ScriptureRef.parse("MAT 1:3")]
REFS = [ref.verse_ref for ref in SCRIPTURE_REFS]
SOURCES = [VERSE_1, VERSE_2, VERSE_3]
DRAFTS = [
    "Libro de la genealogía de Jesucristo, hijo de David, hijo de Abraham.",
    "Abraham engendró a Isaac, Isaac a Jacob, y Jacob a Judá y a sus hermanos.",
    "Judá engendró de Tamar a Fares y a Zara, Fares a Esrom, y Esrom a Aram.",
]
