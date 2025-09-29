#!/usr/bin/env python3
"""
Python Hello World Program - Multiple Examples
This file contains various ways to create a hello world program in Python.
"""

def simple_hello():
    """Simple hello world function"""
    print("Hello, World!")

def personalized_hello(name="World"):
    """Personalized hello function"""
    print(f"Hello, {name}!")

def fancy_hello():
    """A fancier hello world with formatting"""
    message = "Hello, World!"
    border = "=" * len(message)
    print(border)
    print(message)
    print(border)

def interactive_hello():
    """Interactive hello world"""
    try:
        name = input("What's your name? ")
        if name.strip():
            print(f"Hello, {name.strip()}!")
        else:
            print("Hello, Anonymous!")
    except (EOFError, KeyboardInterrupt):
        print("\nHello, World!")

def main():
    """Main function demonstrating different hello world approaches"""
    print("=== Python Hello World Examples ===\n")
    
    print("1. Simple Hello:")
    simple_hello()
    
    print("\n2. Personalized Hello:")
    personalized_hello("Python Developer")
    
    print("\n3. Fancy Hello:")
    fancy_hello()
    
    print("\n4. Interactive Hello:")
    interactive_hello()

if __name__ == "__main__":
    main()