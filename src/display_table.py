from pums_loader import load_pums_persons

people = load_pums_persons(state="NY")

print(people.head(5))

print(people.columns.tolist())