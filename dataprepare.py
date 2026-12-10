'''THis
 module is used to prepare the data for training and testing. It includes functions to load, clean, and preprocess the data. 
 The main function is `prepare_data`, which takes in the raw data and returns the processed data ready for model training and evaluation'''

# with open("tinyShakespeare.txt", "r") as file:
    # Discover all unique characters
    read = file.read().lower()
    read = read.split()
    # print(read)
    frequency = {}
    count_of_unique_words = 0
    for x in read:
        if x in frequency:
            if len(frequency[a]) > 0:

        
    # print(frequency)
    print(len(frequency))
        
