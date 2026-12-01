
import re
import string
import nltk

from nltk.corpus import stopwords

# Download stopwords


# Get English stopwords
stop_words = set(stopwords.words('english')) - {'not', 'no', 'nor'}

def clean_text(text):

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r'<.*?>', ' ', text)

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Remove numbers
    text = re.sub(r'\d+', '', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]

    return ' '.join(words)


# Test preprocessing
if __name__ == "__main__":

    sample = "THIS movie was AMAZING!!! <br /> I loved it so much."

    print("Original Text:")
    print(sample)

    print("\nCleaned Text:")
    print(clean_text(sample))
