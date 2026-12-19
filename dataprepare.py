import pprint as pp
# from sklearn import datasets
import numpy as np
import torch
'''THis
 module is used to prepare the data for training and testing. It includes functions to load, clean, and preprocess the data. 
 The main function is `prepare_data`, which takes in the raw data and returns the processed data ready for model training and evaluation'''

unique_chars = {}
with open('tinyShakespeare.txt', 'r') as file:
    #Discover all unique chars. This would help with the building of the string---
    #---to Integer mapping.
    read_file = file.read()
    split_file = read_file
    # print(split_file) # Debugging

    for x in split_file:
        if x in unique_chars:
            unique_chars[x] = unique_chars[x] + 1

        else:
            unique_chars[x] = 1


# print(len(unique_chars)) #65 unique characters



#Building of the mappings
# Sorted so the char -> int assignment is deterministic between runs.
vocab = sorted(unique_chars)
char_to_index = {ch: i for i, ch in enumerate(vocab)}


def stoi(word):
    '''Encode a string into a list of integer ids, one per character.'''
    return [char_to_index[ch] for ch in word]


# Note: the original `test1 = print(...)` stored None in test1, because print() returns None.
test1 = stoi('banana')
# print(test1) # Debugging

def itos(indices):
    '''Decode a list of integer ids back into a string.'''
    return ''.join(vocab[i] for i in indices)

# Encode the whole corpus (not just the unique chars) as a 1-D tensor of ids.
encode = torch.tensor(stoi(read_file), dtype=torch.long)

# print(encode[:100]) # Debugging

#Splitting the data into train and validation sets
number = int(0.9 *  len(encode))
train_data = encode[:number]
val_data = encode[number:]

#Save the train and validation data to disk.
# Only plain data is saved (no functions), so it loads with torch.load(..., weights_only=True).
# Rebuild stoi/itos from vocab and char_to_index after loading.
torch.save({'train_data': train_data, 'val_data': val_data, 'vocab': vocab, 'char_to_index': char_to_index}, 'data.pt')


    
