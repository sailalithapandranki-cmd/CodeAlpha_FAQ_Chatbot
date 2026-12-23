from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

FAQS = [
    ("How do I submit my internship tasks?", "Upload your code to a public GitHub repo and submit the link in the CodeAlpha form before the deadline."),
    ("How many tasks are required for the certificate?", "You need to complete at least two or three tasks to be eligible for the certificate."),
    ("Will there be a deadline extension?", "Extensions are generally not provided, so submit on time."),
    ("Where can I post my project demo?", "Share screenshots or a short video with your GitHub link on LinkedIn."),
    ("What is Task 2?", "Task 2 is Chatbot for FAQs using NLP similarity matching."),
]

questions = [q for q, _ in FAQS]
answers = [a for _, a in FAQS]

vectorizer = TfidfVectorizer(stop_words="english")
tfidf_matrix = vectorizer.fit_transform(questions)


def get_answer(query: str, threshold: float = 0.2) -> str:
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx = int(scores.argmax())
    if scores[best_idx] < threshold:
        return "Sorry, I couldn't find a matching FAQ. Try asking about submission, certificate, or deadline."
    return answers[best_idx]


def main():
    print("FAQ Chatbot ready! Type 'exit' to quit.\n")
    while True:
        user_q = input("You: ").strip()
        if user_q.lower() in {"exit", "quit"}:
            print("Bot: Bye!")
            break
        print("Bot:", get_answer(user_q), "\n")


if __name__ == "__main__":
    main()