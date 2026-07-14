import torch
from transformers import ( AutoTokenizer,AutoModelForCausalLM,
    Trainer,TrainingArguments,DataCollatorForLanguageModeling
)
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
model = AutoModelForCausalLM.from_pretrained(
    model_name
)

travel_tourism_qa = {
    "What is a travel itinerary?": "A travel itinerary is a detailed plan of your trip, including destinations, activities, transportation, and accommodation.",
    "How do I plan a trip?": "Choose your destination, set a budget, book transportation and accommodation, and prepare a daily itinerary.",
    "What is the best time to visit Goa?": "The best time to visit Goa is from November to February when the weather is pleasant.",
    "What is the best time to visit Ooty?": "The best time to visit Ooty is from October to June.",
    "How can I book a hotel?": "You can book a hotel through travel websites, mobile apps, or directly from the hotel's website.",
    "How can I book flight tickets?": "Flight tickets can be booked online through airline websites or travel booking platforms.",
    "What documents are required for domestic travel?": "A valid government-issued ID proof is usually required.",
    "What documents are required for international travel?": "A valid passport, visa (if required), and travel documents are needed.",
    "What should I pack for a trip?": "Pack clothes, toiletries, medicines, travel documents, chargers, and other essentials.",
    "How do I create a travel budget?": "Estimate expenses for transportation, accommodation, food, shopping, and activities.",
    "What are the top tourist attractions in Hyderabad?": "Charminar, Golconda Fort, Ramoji Film City, and Hussain Sagar are popular attractions.",
    "What are the famous tourist places in India?": "The Taj Mahal, Jaipur, Kerala, Goa, Ladakh, and Kashmir are among the most popular destinations.",
    "How can I find nearby tourist attractions?": "Use Google Maps or travel apps to explore nearby attractions.",
    "What is solo travel?": "Solo travel means traveling alone without companions.",
    "Is solo travel safe?": "Yes, with proper planning, awareness, and safety precautions, solo travel can be safe.",
    "How do I choose a travel destination?": "Consider your budget, interests, weather, and available vacation time.",
    "What is travel insurance?": "Travel insurance provides financial protection against unexpected travel-related issues.",
    "Why is travel insurance important?": "It covers medical emergencies, trip cancellations, lost baggage, and other travel risks.",
    "How do I apply for a tourist visa?": "Apply through the respective country's embassy or official visa portal.",
    "What is the best way to save money while traveling?": "Book early, compare prices, use public transport, and travel during the off-season.",
    "How can I find budget hotels?": "Use hotel booking websites and compare prices before booking.",
    "What are the benefits of online hotel booking?": "It offers convenience, price comparison, discounts, and instant confirmation.",
    "What should I do if my flight is delayed?": "Contact the airline for updates and check your eligibility for compensation or rescheduling.",
    "What should I do if I lose my passport?": "Report it to the local police and contact your country's embassy immediately.",
    "How can I avoid travel scams?": "Book through trusted platforms and avoid sharing sensitive information with strangers.",
    "What is ecotourism?": "Ecotourism promotes responsible travel while protecting the environment.",
    "What are adventure tourism activities?": "Activities include trekking, rafting, scuba diving, paragliding, and camping.",
    "What is cultural tourism?": "Cultural tourism focuses on exploring local traditions, history, and heritage.",
    "How can I travel sustainably?": "Reduce waste, support local businesses, and use eco-friendly transportation whenever possible.",
    "What are the benefits of traveling?": "Travel helps you relax, learn about new cultures, and gain new experiences.",
    "How do I check the weather before traveling?": "Use reliable weather websites or mobile apps.",
    "How early should I reach the airport?": "Arrive at least 2 hours before domestic flights and 3 hours before international flights.",
    "What are the baggage limits for flights?": "Baggage limits depend on the airline and ticket type.",
    "Can I carry medicines while traveling?": "Yes, but carry prescriptions for important medications if needed.",
    "How do I book train tickets?": "Train tickets can be booked online or at railway stations.",
    "How do I book bus tickets?": "Use online bus booking platforms or book directly at the bus station.",
    "What is a boarding pass?": "A boarding pass allows you to board your flight after check-in.",
    "What is online check-in?": "Online check-in allows passengers to confirm their flight before arriving at the airport.",
    "How can I cancel a hotel booking?": "Cancel it through the booking platform according to the cancellation policy.",
    "What are the most popular beaches in India?": "Baga Beach, Marina Beach, Kovalam Beach, and Radhanagar Beach are popular.",
    "What are hill stations?": "Hill stations are towns located in mountainous regions with cool climates.",
    "What is the best season for tourism in India?": "October to March is generally the best season for tourism.",
    "How do I find local restaurants while traveling?": "Use Google Maps or restaurant review apps.",
    "What are local travel guides?": "Local guides help tourists explore destinations with expert knowledge.",
    "What is a travel package?": "A travel package includes transportation, accommodation, and sightseeing in one plan.",
    "How do I exchange foreign currency?": "Exchange currency at banks, airports, or authorized exchange centers.",
    "Can I use international debit or credit cards abroad?": "Yes, if your bank card supports international transactions.",
    "What are the benefits of using Google Maps while traveling?": "It helps with navigation, nearby places, and route planning.",
    "How can I communicate in a foreign country?": "Use translation apps or learn basic local phrases.",
    "What should I do during a medical emergency while traveling?": "Contact local emergency services and your travel insurance provider immediately."
}
import pandas as pd

df = pd.DataFrame(
    list(travel_tourism_qa.items()),
    columns=["Question", "Answer"]
)

print(df)



# Optional: Save to CSV
df.to_csv("insurance_services_100_qa.csv", index=False)

# Optional: Save to Excel
df.to_excel("insurance_services_100_qa.xlsx", index=False)
from datasets import load_dataset
df.to_json("train_data.json",orient="records",indent=4)
dataset=load_dataset("json",data_files="train_data.json")
print(dataset)
def formatting(data):
    return {
    "text":f"""### Question:{data["Question"]}
                ### Answer:{data["Answer"]}"""
        }
dataset=dataset["train"].map(formatting)
print(dataset)
from transformers import AutoTokenizer

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

tokenizer=AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token=tokenizer.eos_token
def tokenize(prompt):
                result=tokenizer(prompt["text"],padding="max_length",
                truncation=True,
                max_length=128)
    result["labels"]=result["input_ids"].copy()
    return result
dataset=dataset.map(tokenize)
print(dataset)
from peft import(LoraConfig,get_peft_model)
config=LoraConfig(r=8,lora_alpha=16,
                target_modules=["q_proj","v_proj"],
                lora_dropout=0.1,bias="none",task_type="CAUSAL_LM")
model=get_peft_model(model,config)
model.print_trainable_parameters()
data_collator=DataCollatorForLanguageModeling(
    tokenizer=tokenizer,mlm=False
)
training_args=TrainingArguments(
    output_dir="./outputs",
    num_train_epochs=5,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    logging_steps=1,
    save_strategy="epoch",
    fp16=True
)
trainer=Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)
trainer.train()
model.save_pretrained("tinyllama_adapter")
tokenizer.save_pretrained("tinyllama_adapter")
device=next(model.parameters()).device
prompt="""### Question:
What types of insurance do you offer?

###Answer:
"""
inputs=tokenizer(prompt,return_tensors="pt")
inputs={k: v.to(device) for k,v in inputs.items()}
with torch.no_grad():
    output=model.generate(**inputs,max_new_tokens=100)
print(tokenizer.decode(output[0],skip_special_tokens=True))