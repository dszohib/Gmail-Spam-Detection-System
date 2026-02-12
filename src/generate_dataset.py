import pandas as pd
import os
import random

def generate_spam_dataset():
    os.makedirs("data", exist_ok=True)

    spam_samples = [
        "Congratulations! You won a free iPhone. Click here now!",
        "Win $1000 cash prize instantly. Limited offer!",
        "Get cheap loans approved in 5 minutes. Apply now.",
        "Earn money from home with this simple trick.",
        "You have been selected for a free gift card.",
        "Exclusive deal! Buy 1 get 1 free. Hurry!",
        "Your account has been hacked. Reset password immediately.",
        "Claim your lottery reward now. Do not miss this chance.",
        "Get 90% discount on medicines today only!",
        "Urgent: Pay your pending invoice to avoid legal action."
    ]

    ham_samples = [
        "Hi, can we schedule a meeting tomorrow?",
        "Please find attached the project report.",
        "Let's catch up over coffee this weekend.",
        "Reminder: Your appointment is confirmed for Monday.",
        "Can you share the updated document?",
        "Thank you for your support and help.",
        "The invoice has been paid successfully.",
        "Your order has been delivered. Thank you for shopping.",
        "Team, please join the call at 4 PM.",
        "Happy Birthday! Have a great year ahead."
    ]

    data = []
    for _ in range(5000):
        if random.random() < 0.4:
            text = random.choice(spam_samples)
            label = "spam"
        else:
            text = random.choice(ham_samples)
            label = "ham"

        data.append([text, label])

    df = pd.DataFrame(data, columns=["text", "label"])
    df.to_csv("data/spam.csv", index=False)

    print("✅ Dataset generated: data/spam.csv")

if __name__ == "__main__":
    generate_spam_dataset()
