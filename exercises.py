# Exercise 1
x = 52633
for i in range(2, x):
    if x % i == 0:
        print(i)

# Exercise 2
def print_factor(x):
    for i in range(2, x):
        if x % i == 0:
            print(i)

# Exercise 3
l = [52633, 8137, 1024, 999]
for n in l:
    print(f"Factors of {n}:")
    print_factor(n)
    print("----")
