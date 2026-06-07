from typing import typedDict

class Person(typedDict):
    
    name: str
    age: int
    
new_person = Person(name="Alice", age=30)

print(new_person)
