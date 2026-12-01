# KhmerSense gold set — labelling guide

This guide is for whoever hand-labels the **gold set**: real Khmer, mixed Khmer–English and English comments with human sentiment and emotion labels. The gold set is the only data that shows how the model performs on the kind of text people will actually paste in, so label carefully and consistently.

## 1. What to collect

- **Target:** 300–500 comments in total.
- **Language mix (approximate):** 60% Khmer, 30% mixed Khmer–English, 10% English. English matters least here because the public training data is English.
- **Real comments only.** Use public comments from Facebook pages, YouTube, TikTok, news sites, forums and similar places. Spread them across topics such as food, shopping, services, entertainment, news, school and work.
- **Do not** write your own sentences, translate English sentences into Khmer, or generate text with an AI tool. Real code-switching is what we need to measure.
- **Do not** choose comments by guessing what the model will get right. Take them as you find them, but try to cover every emotion. If a class is rare (fear, for example), it's fine to have fewer of it; just don't invent any.

### Privacy (required)

Before you save a comment, replace personal details with placeholders:

| Replace | With |
|---|---|
| People's names and @mentions | `[NAME]` |
| Links | `[URL]` |
| Phone numbers | `[PHONE]` |

Don't record usernames or profile links. The gold file stays on your laptop and is git-ignored. Do not publish the raw comments.

## 2. File format

Start from `training/data/gold/gold_template.csv` and save your file as `training/data/gold/gold_v1.csv`.

> **Excel users:** save with *File → Save As → **CSV UTF-8 (Comma delimited)***. Plain "CSV" can corrupt Khmer characters.

| Column | Required | Values |
|---|---|---|
| `id` | yes | Unique, e.g. `g0001`, `g0002`, … |
| `text` | yes | The comment, with personal details replaced |
| `sentiment` | yes | `positive` / `neutral` / `negative` |
| `emotion` | yes | `joy` / `sadness` / `anger` / `fear` / `surprise` / `stress` / `neutral` |
| `confidence` | yes | `sure` / `unsure` |
| `source_type` | yes | `facebook` / `youtube` / `tiktok` / `news` / `forum` / `other` |
| `topic` | optional | Free text, e.g. `food`, `phone shop`, `exam` |
| `annotator` | yes | Your initials |
| `notes` | optional | Anything odd, such as sarcasm, two emotions, or slang |

Leave the `language` column out. The validation script detects it automatically.

## 3. Sentiment: the writer's overall attitude

| Label | Use when | Examples (meaning in English) |
|---|---|---|
| `positive` | Approval, praise, happiness, thanks, recommendation | "This food is delicious, I'll come again" |
| `negative` | Complaint, criticism, disappointment, anger, worry | "Delivery took 3 days, very bad service" |
| `neutral` | A question, a fact, an announcement, or no clear attitude | "What time does the shop open?", "Price 5$" |

Rules:

- If the comment is **sarcastic**, label what the writer actually means. "Wow great service, waited 2 hours" is **negative**. Mention the sarcasm in `notes`.
- If it **mixes** positive and negative, choose the dominant one. If neither clearly wins, choose `neutral`, set `confidence = unsure`, and explain in `notes`.
- Judge the **writer's** attitude, not the topic. A calm news comment about an accident is `neutral` unless the writer expresses a feeling.

## 4. Emotion: the main feeling the writer expresses

Choose **one**, the strongest emotion actually expressed.

| Label | Meaning | Not to be confused with |
|---|---|---|
| `joy` | Happiness, delight, excitement, gratitude, pride, amusement | — |
| `sadness` | Sadness, disappointment, loss, regret, loneliness | `anger`: sadness is hurt, anger is blaming or hostile |
| `anger` | Anger, annoyance, frustration aimed at someone or something, insults | `stress` |
| `fear` | Being scared or anxious about a threat or danger: something bad that might happen | `stress`: fear is about a threat, stress is about pressure |
| `surprise` | Astonishment or disbelief, good or bad | — |
| `stress` | Pressure, overwhelm, exhaustion, too much to do, deadlines, exams, money pressure | `fear`, `sadness` |
| `neutral` | No clear emotion: questions, facts, plain statements | — |

## 5. Sentiment and emotion are independent

Label **sentiment first**, then emotion, and decide each one separately. Never pick one *because* of the other. These combinations are all valid:

| Comment (meaning) | Sentiment | Emotion |
|---|---|---|
| "Wow, I won the lucky draw!" | positive | surprise |
| "Wow, the price went up again?!" | negative | surprise |
| "Service is so slow, I'm angry" | negative | anger |
| "So many exams this week, I'm exhausted" | negative | stress |
| "Thank you, the food was delicious" | positive | joy |
| "Is this shop open on Sunday?" | neutral | neutral |
| "Good luck everyone with the exam tomorrow" | positive | neutral |

## 6. Consistency checks

- **Re-label a sample later.** About a week after finishing, re-label 50 random comments without looking at your first labels. The validation script compares the two passes. If they often disagree, the guide needs clearer rules.
- **Get a second person if you can.** A second annotator labelling the same 100 comments is the standard way to measure how reliable the labels are.
- **Don't look at model predictions while labelling.**

## 7. Check your file

```powershell
.venv\Scripts\python.exe -I training\src\validate_gold.py training\data\gold\gold_v1.csv
```

The script reports invalid labels, empty or duplicate texts, the detected language mix and class counts. It never changes your file.
