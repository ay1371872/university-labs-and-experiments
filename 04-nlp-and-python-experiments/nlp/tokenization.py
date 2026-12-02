import nltk
from nltk.tokenize import sent_tokenize, word_tokenize

# Function for tokenization + filtration
def clean_text(paragraph):
    print("\nOriginal Text:\n", paragraph)

    # 1. Sentence Tokenization
    sentences = sent_tokenize(paragraph)
    print("\nSentences:\n", sentences)

    final_output = []

    for s in sentences:
        # 2. Word Tokenization
        words = word_tokenize(s)
        print("\nWords in sentence:" words), 

        # 3. Keep only alphabetic words
        filtered = [w for w in words if w.isalpha()]

        # 4. Convert to lowercase
        filtered = [w.lower() for w in filtered]

        final_output.append(filtered)

    return final_output


# INPUT TEXT
text = """Hello World! 1234. This is a test: NLP is fun 😊.
Bonjour, tout le monde! Let's code 24/7."""

# Run function
result = clean_text(text)

print("\nFinal Clean Tokens:")
print(result)
