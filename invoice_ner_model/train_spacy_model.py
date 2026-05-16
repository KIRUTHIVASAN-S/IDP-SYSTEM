import spacy
from spacy.training.example import Example

nlp = spacy.blank("en")
ner = nlp.add_pipe("ner")

# Labels
ner.add_label("INVOICE_NO")
ner.add_label("DATE")
ner.add_label("AMOUNT")

# Training data (sample — you can expand)
TRAIN_DATA = [
    ("Invoice 12345 Date 12/05/2024 Total 500.00",
     {"entities": [(8, 13, "INVOICE_NO"), (19, 29, "DATE"), (36, 42, "AMOUNT")]})
]

optimizer = nlp.begin_training()

for i in range(30):
    for text, annotations in TRAIN_DATA:
        example = Example.from_dict(nlp.make_doc(text), annotations)
        nlp.update([example])

# Save model
nlp.to_disk("invoice_ner_model")

print("Model saved!")