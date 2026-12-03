
from jiwer import process_words

reference = """
HE TRANSLATED AT AN EARLY AGE CHIEFLY BETWEEN
EIGHTEEN FORTY FIVE AND EIGHTEEN FORTY NINE A GREAT NUMBER OF
POEMS BY THE ITALIANS CONTEMPORARY WITH DANTE OR PRECEDING HIM
AND AMONG OTHER THINGS HE MADE A VERSION OF THE WHOLE VITA NUOVA
PROSE AND VERSE
"""

prediction = """
HE TRANSLATED AT AN EARLY AGE CHIEFLY BETWEEN
EIGHTEEN FORTY FIVE AND EIGHTEEN FORTY NINE A GREAT NUMBER OF
POEMS BY THE ITALIANS CONTEMPORARY WITH DANTE OR PRECEDING HIM
AND AMONG OTHER THINGS HE MADE A VERSION OF THE WHOLE VITANOIVA
PROSE AND VERSE
"""

result = process_words(reference, prediction)

print("Reference words:", result.hits + result.substitutions + result.deletions)
print("Correct words:", result.hits)
print("Substitutions:", result.substitutions)
print("Deletions:", result.deletions)
print("Insertions:", result.insertions)
print(f"Word Error Rate: {result.wer * 100:.2f}%")
