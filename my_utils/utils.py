import numpy as np
import pandas as pd
import csv
from scipy.stats import rankdata
import os
import shutil
import time
import toml
import tomli as tomllib
import re
import json
import orjson
from typing import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import compress
import fnmatch
import random
import string
import pycountry
import warnings

from my_utils.jsonhelper import nparrayEncoder


# This script contains standalone helper functions only # 

def translateSringToIndex(arr=np.array([[]]), arr_header=np.array([]),groupCln_str=[]):
  # groupCln_str -> contains header names of column of type string
  # groupCln_num -> contains header names of column of type numeric (float or int)
  
  # Create array of indices for each string column and create dict for translation of indices to strings #
  groupClnStr_idx = np.where(np.isin(arr_header, groupCln_str))[0]
  string_idxArr = np.empty((len(arr),len(groupClnStr_idx)),dtype=int)
  uniqueStr_dict = {}

  for i, cln in enumerate(groupCln_str):
    clnIdx = groupClnStr_idx[i]
    unique_stings, string_idxList = np.unique(arr[:,clnIdx],return_inverse=True)
    # Store the unique strings in the dictionary
    uniqueStr_dict[cln] = unique_stings
    # Store the indices in the array
    string_idxArr[:, i] = string_idxList

  return string_idxArr, uniqueStr_dict

def translateSringToIndex(arr=np.array([[]]), arr_header=np.array([]),groupCln_str=[]):
  # groupCln_str -> contains header names of column of type string
  # groupCln_num -> contains header names of column of type numeric (float or int)
  
  # Create array of indices for each string column and create dict for translation of indices to strings #
  groupClnStr_idx = np.where(np.isin(arr_header, groupCln_str))[0]
  string_idxArr = np.empty((len(arr),len(groupClnStr_idx)),dtype=int)
  uniqueStr_dict = {}

  for i, cln in enumerate(groupCln_str):
    clnIdx = groupClnStr_idx[i]
    unique_stings, string_idxList = np.unique(arr[:,clnIdx],return_inverse=True)
    # Store the unique strings in the dictionary
    uniqueStr_dict[cln] = unique_stings
    # Store the indices in the array
    string_idxArr[:, i] = string_idxList

  return string_idxArr, uniqueStr_dict


def cln_to_num(data:np.array,header:np.array,clnNames:list):
  # Dictionary to store mappings for back-translation
  index_mappings = {}
  # Identify column indices based on clnNames in header
  header_indices = [np.where(header == item)[0][0] for item in clnNames]
  # initialze arr for converted data type #
  processed_columns  = np.empty((data.shape[0],len(clnNames)))
  # Process each column specified in clnNames
  for i, idx in enumerate(header_indices):
      col_data = data[:, idx]       
      # Try to determine if the column contains "true" strings or numeric values
      try:
          # Convert to integer or float if possible
          processed_columns[:, i] = col_data.astype(float)
      except ValueError:
          # Column is a "true" string; map to unique integer indices
          unique_strings, col_indices = np.unique(col_data, return_inverse=True)
          processed_columns[:, i] = col_indices  # Store integer indices
          # Store mapping for back-translation
          index_mappings[header[idx]] = dict(enumerate(unique_strings))
  return processed_columns, index_mappings

def normalize_ranks(ranks):
  min_values=[]
  max_values=[]
  norm_ranks = np.zeros_like(ranks)
  for tidx in range(ranks.shape[1]):
      minT = np.min(ranks[:, tidx])
      maxT = np.max(ranks[:, tidx])
      rangeT = maxT - minT
      min_values.append(minT)
      max_values.append(maxT)
      if rangeT > 0:
        norm_ranks[:, tidx] = (ranks[:, tidx] - minT) / rangeT
      else:
        # Handle the case where all ranks are the same
        norm_ranks[:, tidx] = 1
  min_max_dict = {'min_values': min_values, 'max_values': max_values}
  return norm_ranks, min_max_dict


def reverse_normalize(normRanks,minT,maxT):
  original_value = normRanks*(maxT - minT) + minT # norm_value
  return original_value


def calculate_relative_values(targetArr=np.array([[]]), group_indices=[]):
  # Convert to np.array #
  targetArr_float = np.asarray(targetArr, dtype=float)
  group_indices = np.asarray(group_indices)

  # Get unique group indices and the inverse mapping
  unique_groups, inverse_idx = np.unique(group_indices, return_inverse=True)
  # Calculate group sums for each column using bincount and inverse indices
  group_sums = np.vstack([np.bincount(inverse_idx, weights=targetArr_float[:, col], minlength=len(unique_groups))
                          for col in range(targetArr_float.shape[1])]).T
  
  # Calculate group sizes for each unique group to compute the mean
  group_sizes = np.bincount(inverse_idx, minlength=len(unique_groups)).reshape(-1, 1)
  
  # Calculate means, ensuring no division by zero
  group_means = np.divide(group_sums, group_sizes, out=np.ones_like(group_sums), where=group_sizes != 0)
  
  # Use broadcasting to map means to each row in the target array
  relative_values = targetArr_float / group_means[inverse_idx]
  return relative_values


def find_uniqueGroups(arr, arr_header, groupCln_num, groupCln_str):
  string_idxArr, uniqueStr_dict = translateSringToIndex(arr, arr_header, groupCln_str)
  groupCln_idx = np.where(np.isin(arr_header,groupCln_num))[0]
  
  unique_groups, group_indices = np.unique(np.column_stack((string_idxArr, arr[:,groupCln_idx].astype(int))),axis=0, return_inverse=True)

  # Check how many rows there are in each group #
  group_counts = np.bincount(group_indices)
  # Create a DataFrame to display the table
  #table_data = {'Group': unique_groups[:, 0], 'Count': group_counts}

  return unique_groups, group_indices


def clearFolders(foldersPathList):
  for folder in foldersPathList:
    for filename in os.listdir(folder):
        file_path = os.path.join(folder, filename)
        try:
            if os.path.isfile(file_path) or os.path.islink(file_path):
                os.unlink(file_path)
            elif os.path.isdir(file_path):
                shutil.rmtree(file_path)
        except Exception as e:
            print('Failed to delete %s. Reason: %s' % (file_path, e))

def calculate_progress(futures):
  allFuturesFinished=False
  while(not allFuturesFinished):
      progressTracker=0
      alljobsDone=True
      for index,thrd in enumerate(futures):
          if(thrd.done()):
              progressTracker+=1
          else:
              alljobsDone=False
      allFuturesFinished=alljobsDone
      progress = progressTracker/len(futures)*100
      print("Progress:  "+str(progress)+"%")
      time.sleep(1)

def compare_lists(list1,list2):
  # Find indices of elements in list1 not in list2
  unique_to_list1 = [i for i, element in enumerate(list1) if element not in list2]
  # Find indices of elements in list2 not in list1
  unique_to_list2 = [i for i, element in enumerate(list2) if element not in list1]
  return unique_to_list1, unique_to_list2


def check_OneDimListIdentity(list1,list2):
  if list1 == list2:
     print("List1 identical to list2. Continue analysis.")
  else:
    differences = [(i, list2[i], list1[i]) for i in range(min(len(list2), len(list1))) if list2[i] != list1[i]]
    # Optionally, handle cases where one list is longer than the other
    if len(list2) != len(list1):
        longer_list = "header" if len(list2) > len(list1) else "list1"
        print(f"{longer_list} is longer.")
    # Print differences
    for diff in differences:
        print(f"Position {diff[0]}: header has {diff[1]}, list1 has {diff[2]}")
    raise Exception("\n List2 differs from list1. Check - must be the same.")


def check_OneDimArrIdentity(arr1, arr2):
    if np.array_equal(arr1, arr2):
        print("Array1 identical to Array2. Continue analysis.")
    else:
        # Find indices where arrays differ
        differences = np.where(arr1 != arr2)[0]
        if len(differences) > 0:
            # Print differences
            for idx in differences:
                print(f"Position {idx}: arr1 has {arr1[idx]}, arr2 has {arr2[idx]}")
        
        # Optionally, handle cases where one array is longer than the other
        if arr1.size != arr2.size:
            longer_arr = "arr2" if arr2.size > arr1.size else "arr1"
            print(f"{longer_arr} is longer.")

        raise Exception("\n arr2 differs from arr1. Check - must be the same.")


def get_default_config_path(config_path):
    # Define the default path relative to this script's directory or a fixed location
    sub_dir = "keras-nn-pipeline/configfiles/config_model_loop/"  # Gets the directory where the script is located
    default_config_path = os.path.join(sub_dir, config_path)
    return default_config_path

def load_configuration(config_path):
    try:
      #print("Configfile: "+config_path)
      with open(config_path, "rb") as f:
          config = tomllib.load(f)
      return config
    except FileNotFoundError:
        print(f"Configuration file not found: {config_path}")
    except Exception as e:
        print(f"Failed to load configuration: {e}")

def save_config(configfile, path):
    # Save config log file to output folder #
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        toml.dump(configfile, f)

def extendHeader_byModTarget(target_arr, pattern, header=[]):
  target_arrMod=[]
  for target in target_arr:
    target_arrMod.extend([pattern+target])
  header.extend(target_arrMod)
  return target_arrMod, header

def filterNP_variableInData(dataArr,varClnIdx,varLevels):
    if type(varLevels[0]) != type(dataArr[0, varClnIdx]):
        # Convert levels to the dtype of self.results_data[:, varClnIdx]
        varLevels = [type(dataArr[0, varClnIdx])(x) for x in varLevels]
        warnings.warn("List of levels to be filtered has different dtype than selected column. List of levels dtype was transfomed.")
    mask = np.isin(dataArr[:, varClnIdx], varLevels)
    if not max(mask): warnings.warn('Zero rows have been filted.')
    #self.results_data = my_utils.filterNP_variableInData(self.results_data,varClnIdx,levels)
    else: print(str(dataArr.shape))
    return dataArr[mask]

def filterNP_multipleVariables(dataArr, varClnIdx, varLevelsArr):
  """
  dataArr: array to be filtered
  varClnIdx: cln in dataArr which need to match entries in cln of varLevelsArr, 
  order of indicies in varClnIdx need to correspond to oder of cln in varLevelsArr
  varLevelsArr: arr of unique entry combinations (multiple cln) to be filtered.
  Only when all entries within a row of dataArr corspond to entries in varLevelsArr
  with in a row the row will be filtered (True).
  """
  # Extract relevant columns from dataArr
  extracted_columns = dataArr[:, varClnIdx].astype(float)

  # Create a mask for matching rows
  mask = np.any(np.all(extracted_columns[:, None, :] == varLevelsArr[None, :, :], axis=-1), axis=-1)

  if not max(mask): raise Warning('Zero rows have been filted.')

  # Filtering dataArr to keep only matching rows
  dataArr = dataArr[mask]
  return dataArr


def filterPD_valueRange(df,column,min,max):
    filtered_df = df[(df[column] >= min) & (df[column] <= max)]
    return filtered_df

def dropCln(dataset,dtype_list,dropColumns=[]):
  delidx_list = []
  for col in dropColumns:
    for colidx in range(len(dtype_list)):
      if dtype_list[colidx].header == col:
        delidx = dtype_list[colidx].arrpos
        if dtype_list[colidx].cat !=[]:
          for catidx in range(len(dtype_list[colidx].cat)):
            delidx2 = delidx + catidx
            delidx_list.append(delidx2)
        else: delidx_list.append(delidx)
  dataset = np.delete(dataset,sorted(delidx_list, reverse=True), axis=1)
  return dataset

def patternCount_dict(list): 
    # Dictionary to count occurrences of each base pattern # 
    pattern_counts = {}
    # Regular expression to identify the base pattern (remove trailing digits and underscores)
    pattern_regex = re.compile(r"(.+?)(\d*)$")
    # Populate pattern_counts with counts of each base pattern
    for name in list:
        match = pattern_regex.match(name)
        if match:
            # Base pattern without the trailing digits
            base_pattern = match.group(1)
            pattern_counts[base_pattern] = pattern_counts.get(base_pattern, 0) + 1
    return pattern_counts

# creat dict from any class instance #   
def export_dictToJson(path,dictionary):
  dictionary_string = json.dumps(dictionary, indent=4, cls=nparrayEncoder)
  with open(path, 'w') as file:
    file.write(dictionary_string)
  #with open(path, "w") as f: # used before
  #  json.dump(dictionary_string, f, default=default_converter)
          

# A helper function to convert numpy data types to python native data types
def default_converter(o):
    if isinstance(o, np.float32):
        return float(o)
    raise TypeError(f'Object of type {o.__class__.__name__} is not JSON serializable')


def import_jsonToDict(path):
  dictionary={}
  with open(path)as f:
    dictionary = json.load(f)
  return dictionary

def set_attrFromDict(classInstance, dictionary, parent_keys=''):
  for key, value in dictionary.items():
      # Form the new attribute name by concatenating keys (if parent_keys is not empty)
      attr_name = f"{parent_keys}_{key}" if parent_keys else key
      if isinstance(value, dict):
          # If the value is a dictionary, recurse with updated parent_keys
          set_attrFromDict(classInstance, value, attr_name)
      else:
          # Set the attribute on the class instance
          setattr(classInstance, attr_name, value)

      # No need to return the altered classInstance since classes are passed by 
      # reference in python (changes effective everywhere)
          
def pass_classAttr(source, target, excludeSpecMethods = True):
    """
    Parameters:
    - source: The object to copy attributes from.
    - target: The object to copy attributes to.
    - exclude_special_methods: If True (default), special methods and attributes (those starting with '__') are not copied.
    """
    for attr_name in dir(source):
        if excludeSpecMethods and attr_name.startswith('__'):
            continue  # Skip special methods/attributes if specified
        attr_value = getattr(source, attr_name)
        setattr(target, attr_name, attr_value)

def extract_feature_prefixes(data_keys,temporalDim=True):
    # Pattern to capture the base part of the feature name that includes:
    # - A depth range (e.g., _0-5cm)
    # - A two-digit suffix typically representing a time period (e.g., _01, _02)
    if temporalDim:
      #pattern = re.compile(r"^(.*?)(?:_\d{2,3}cm|_\d{2})$")  # Adjusted to handle depth or two-digit numbers
      pattern = re.compile(r"^(.*?)(?:_\d{2})$")
      patternDim = re.compile(r"_(\d{2})$")
    else:
      pattern = re.compile(r"^(.*?)(?:_\d{1,2}-\d{1,3}cm)$")
      patternDim = re.compile(r"_(\d{1,2}-\d{1,3}cm)$")
    
    unique_prefixes = set()
    unique_dims = set()
    prefix_count = {}
    
    for key in data_keys:
        base_match = pattern.match(key)
        if base_match:
            base_prefix = base_match.group(1)
            unique_prefixes.add(base_prefix)
            if base_prefix in prefix_count:
                prefix_count[base_prefix] += 1
            else:
                prefix_count[base_prefix] = 1
        
        dim_match = patternDim.search(key)
        if dim_match:
            unique_dims.add(dim_match.group(1))
    
    # Remove those features from data_keys that occure less often as there are unique_dims #
    print(prefix_count)
    # Determine prefixes to keep
    prefixes_to_keep = {prefix for prefix, count in prefix_count.items() if count >= len(unique_dims)}
    # Filter data_keys and unique_prefixed based on valid prefixes 
    data_keysMod = [key for key in data_keys if any(prefix in key for prefix in prefixes_to_keep)]

    # Recalculate unique_prefixes based on the filtered data_keys
    unique_prefixes = set()
    for key in data_keysMod:
        match = pattern.match(key)
        if match:
            unique_prefixes.add(match.group(1))

    return data_keysMod ,list(unique_prefixes), list(unique_dims)

def pivotLonger_features(df, feature_prefixes):
    # Extract the number of features and periods from the column names
    feature_details = {}
    for prefix in feature_prefixes:
        # Filter columns for each feature prefix and extract periods
        columns = [col for col in df.columns if col.startswith(prefix)]
        periods = [int(col.split('_')[-1]) for col in columns]
        num_periods = len(periods)
        num_features = len(columns) // num_periods
        
        feature_details[prefix] = {
            'num_periods': num_periods,
            'num_features': num_features,
            'columns': columns
        }

        # Reshape data from wide to long format
        reshaped_data = df[columns].values.reshape(-1, num_periods, num_features)
        print(f"{prefix} reshaped data shape: {reshaped_data.shape}")

    return feature_details

# Assuming `arr` contains feature data sequenced by periods then features
# Reshape to concatenate these into a single array with a new shape
def reshape_data2(arr, num_samples, num_periods, num_features):
    # Initialize an empty array of shape (num_samples, num_periods, num_features)
    reshaped_array = np.empty((num_samples, num_periods, num_features))

    # Fill the reshaped array
    for i in range(num_features):
        for j in range(num_periods):
            index = i * num_periods + j
            reshaped_array[:, j, i] = arr[index]  # Assuming each `arr[index]` is of shape (num_samples, )

    return reshaped_array

# Reshape the data into a (samples, periods, features) format
def reshape_data(arr, num_periods, num_features):
    num_features_check = arr.shape[1] // num_periods
    if (num_features != num_features_check): 
       raise Exception("specified number of features and number of dimensions does not match input data")
    reshaped_array = np.empty((arr.shape[0], num_periods, num_features))

    for i in range(num_features):
        for j in range(num_periods):
            index = i * num_periods + j # cln index
            feature_data = arr[:,index]
            reshaped_array[:, j, i] = feature_data

    return reshaped_array

def concatenate_two_string_lists(stringList1, stringList2, sep="_"):
    concatList = []
    # Iterate through each element of the first list
    for feature in stringList1:
        # Iterate through each element of the second list
        for dim in stringList2:
            # Concatenate feature and dim and append to concatList
            concatList.append(feature + sep + dim)
    return concatList


def delete_emptyDictElement(dataset_dict):
  for key, arr in list(dataset_dict.items()):
   if arr.shape[1]==0:
       del dataset_dict[key]
  return dataset_dict


# Function to combine all arrays in layer_dict into one array
def combine_arrays(layer_dict):
    combined_array = np.vstack(list(layer_dict.values()))
    return combined_array


def get_colPos_in_headerlist(header:list,colnames:list):
   colIdx = [header.index(col) for col in colnames]
   return colIdx


def filter_variableInData(data,var_clnIdx,var_levels):
  # Filter levels of interest #
  data = data[
      np.isin(data[:, var_clnIdx], var_levels)
  ]
  return data

def get_file_seperator(filepath):
    ext = os.path.splitext(filepath)[1]
    if ext == '.csv': sepcha = "," 
    else: sepcha = "\t"
    return sepcha


def load_dataset_NPobj(path):
    # old function name load_dataset()
    sepchar = get_file_seperator(path)
    with open(path, newline='', encoding='utf-8-sig') as f: #encoding='latin-1'
        reader = csv.reader(f,delimiter=sepchar)   # txt files
        header = next(reader)            
        data = list(reader)
        
    # Transform into np.array #   
    data = np.array(data,dtype=object)
    header = np.array(header,dtype=str)
    return data, header

####
def find_missingStr_inHeader(header,strList:list):
  header_set = set(header)
  str_set = set(strList)
  missing_str = str_set - header_set
  return missing_str


def mtx_executor(nofWorker, func: Callable, iterable, *args):
    futures = []
    with ThreadPoolExecutor(max_workers=nofWorker) as executor:
        for key, layer in iterable:
            future = executor.submit(func, key, layer, *args)
            futures.append(future)
        calculate_progress(futures)


def load_fileToArr(path):
    # works only for data tables with only numeric content
    # Find file seperator #
    sepchar = get_file_seperator(path)
    # Reading the file into a NumPy array (all columns turned to float, categorical features and empty cells are read as nan) #
    arr = np.genfromtxt(path, delimiter=sepchar, encoding='utf-8', skip_header=1, dtype=np.float64)

    # Keep the header separately as list #
    with open(path, 'r', encoding='latin-1') as f:
      header = f.readline().strip().split(sepchar)
    return arr, header


def aggregate_features(dataOrg,extracted_data):
    """
    Aggregate (mean) row-wise across columns of each array in extracted_data and store into a single NumPy array.
    """
    idx = 0 
    aggArr = np.empty((dataOrg.shape[0],len(extracted_data)))
    for key, arr in extracted_data.items():
        # Calculate the mean across columns for each row
        mean_values = np.nanmean(arr.astype(float), axis=1, keepdims=True)
        aggArr[:,idx] = mean_values.flatten()
        idx +=1
    return aggArr


def get_clnGroup_indices(header:np.array, group_patterns:list, agg_suffix:list):
  """
  Get column indices for each group of columns across all agg_suffix.
  group_patterns contains the strings which define a group of cln.
  agg_suffix contains the strings which define the aggregation dimensions
  of each group.
  """
  feature_indices = {prefix: [] for prefix in group_patterns}
  for prefix in group_patterns:
      for suffix in agg_suffix:
          column_name = f"{prefix}_{suffix}"
          if column_name in header:
              index = np.where(header == column_name)[0]
              if index.size > 0:
                feature_indices[prefix].append(index[0])
              else:
                print(f"Feature {column_name} is not available.")
  return feature_indices

def extract_features(arr, feature_indices):
  """
  Main function to extract features based on prefixes and agg_suffix.
  """
  # Retrieve the columns for each feature group
  extracted_data = {}
  for prefix, indices in feature_indices.items():
      extracted_data[prefix] = arr[:, indices]
  return extracted_data


def main_colAgg(arr, arr_header, grpCln=[], prefix:list=[], dimensions=[]):
  """
  Aggregate values of same row across columns. E.g. across depths or across months.
  """
  feature_indices = get_clnGroup_indices(arr_header,prefix, dimensions)

  # Extract the features
  group_dict = extract_features(arr, feature_indices)
  aggArr = aggregate_features(arr, group_dict)
  coorIdx = [np.where(arr_header == item)[0][0] if item in arr_header else None for item in ['lat','long']+grpCln]
  aggArr = np.hstack((arr[:,coorIdx],aggArr))
  aggArr_header = np.array(['lat','long']+grpCln+prefix)
  return aggArr, aggArr_header, prefix

def cummulate_feature(arr, arr_header, clnFeature, noDays = 30):
  idx = np.where(arr_header == clnFeature)[0][0]
  arr[:,idx] = arr[:,idx]*noDays
  return arr
   
def months_to_days(noMonths:int):
   noDays = noMonths*30
   return noDays
   

def round_cln(arr:np.array,clnIdx:list,digits:int):
   arr[:,clnIdx]=np.around(arr[:,clnIdx].astype(float),digits)
   return arr

def pd_pivot_wider(df:pd.DataFrame, pivotCln:str, parameterColNames:list):
    # Remove not needed columns #
    if len(parameterColNames)<1:
      parameterColNames = [col for col in df.columns if col not in [pivotCln]+['lat', 'long']]
       
    keepCols = [pivotCln] +['lat', 'long'] + parameterColNames
    # Filter only keepCols from df and remove others #
    dfClean = df[keepCols]
    dfClean = dfClean.rename(columns={'sand_adj': 'sand',})

    # Get the list of variable names dynamically
    value_columns = [col for col in dfClean.columns if col not in [pivotCln]+['lat', 'long']]

    # Pivot the DataFrame to wide format using the dynamic list of value columns
    wide_df = dfClean.pivot(index=['lat', 'long'], columns=pivotCln, values=value_columns)
    # Reset the index to make 'lat' and 'long' as regular columns
    wide_df = wide_df.reset_index()
    # Flatten the multi-level column index
    wide_df.columns = [f'{param}_{level}' for param, level in wide_df.columns]

    # Sort columns for better readability
    wide_df = wide_df.rename(columns={'lat_': 'lat','long_':'long'})
    wide_df = wide_df[['lat', 'long'] + sorted(wide_df.columns[2:])]

    # Remove rows with missing values for all value_columns
    value_columns = [col for col in wide_df.columns if col not in ['lat', 'long']]
    wide_dfFiltered = wide_df.dropna(subset=value_columns, how='all')

    return  wide_dfFiltered

def search_pattern(string, patternList):
    for pattern in patternList:
        if pattern in string:
            return True, pattern
    return False, None


def save_outputJSON(dict_allMaps, path, filename):
    json_string = json.dumps(dict_allMaps, indent=4, cls=nparrayEncoder)
    file_path = os.path.join(path, filename)
    with open(file_path, 'w') as file:
      file.write(json_string)


def find_callable(args):
    # Extracting the function from args
    for arg in args:
        if callable(arg):
            func_in_args = arg
            return func_in_args
    return None


def get_aggStr(aggMethode=np.nanmedian):
    if aggMethode is None:
        return None
    aggMethode_map = {
        np.nanmedian: "median",
        np.nanmean: "mean",
        np.nanstd: "sd"
    }
    aggMethode_str = aggMethode_map.get(aggMethode)
    if aggMethode_str is None:
        raise Exception("Non-defined aggregation method chosen.")

    return aggMethode_str


#### defs from input data set assembly #####

# General utility functions #
def load_filelist_asPandas(path,namePattern,multiple_files):
    os.chdir(path)
    #Merge soil data GLX output files#
    output_path = path+'concaternated_dataAll.txt'
    output_exists= os.path.isfile(output_path)
    envList = []
    if not output_exists:
        if multiple_files:
            file_list = fnmatch.filter(os.listdir('.'),namePattern)
            for f in file_list:
                wDF=pd.read_table(f, encoding ='utf-8-sig')
                envList.append(wDF)
            envDF = pd.concat(envList, axis=0, ignore_index=True)

            # Save concaternated file #
            envDF.to_csv(output_path, sep='\t', index=False)
        else:
            filepath=path+'/'+namePattern
            envDF = pd.read_table(filepath, encoding ='utf-8-sig')
    else:
        envDF = pd.read_table(output_path, sep='\t', encoding ='utf-8-sig')
        # Filter example coordinates - just for testing #
        #envDF = envDF[envDF['latlong'].isin(['50.2494444444444,8.086388888888889','52.075552777777794,6.83614444444444'])] #weather
        #envDF = envDF2[envDF2['latlong'].isin(['50.2494444444444,8.08638888888889','52.0755527777778,6.83614444444444'])] #soil

    return envDF


# 1. Define Outersect function, ar1 and ar2 must be one-dimensional np.arrays #
# ar1 is the Pheno file (larger than ar2), ar2 is the marker file, does only find entries present in ar1 but not in ar2 #
# e.g., used to exluded genotypes from the phenotype file that have no marker data in the genotypic data file #
def outersect(ar1,ar2):
    outersection=np.empty([len(ar1),1],dtype=object)
    NoOfMissing=0
    for genoIdx,geno in enumerate(ar1):
        intersect=[]
        for genoIdx2,geno2 in enumerate(ar2):
            if geno==geno2:
                intersect.append(geno2)
        if len(intersect)<1:
            outersection[NoOfMissing,]=geno
            #outersection.append(geno) #TODO change append function
            NoOfMissing+=1
    outersection=outersection[0:(NoOfMissing-1),:]
    return outersection

def findIdx_closest_value(array, value):
    # convert array to a numpy array
    array = np.array(array)
    # find the absolute difference of each element with the value
    diff = np.abs(array - value)
    # get the index of the minimum difference
    idx = diff.argmin()
    # return the index
    return idx

# Function to round the first two numbers in a string to 5 decimal places
def round_coordinates(entry):
    parts = entry.split(',')
    if len(parts) >= 2:
        parts[0] = f'{float(parts[0]):.5f}'
        parts[1] = f'{float(parts[1]):.5f}'
    return ','.join(parts)

# Custom function to check if all elements in an object np.array are nan
def all_nan(arr):
    for item in arr:
        if not (isinstance(item, float) and np.isnan(item)):
            return False
    return True

# Merge multiple columns #
def mergeCol(df, colIdxList=[] ,sep=","):
    str_split=np.empty((len(df),1),dtype=object)
    for lineidx, line in enumerate(df):
        str_split[lineidx]=sep.join([str(n) for n in df[lineidx][colIdxList]])
    return str_split  

# Generate list of col indices of 2nd duplicated col to be used to delete this columns #
def del_duplicated_col(header):
  # Initialize an empty list to store unique column names and their indices
  unique_indices = []
  # Create a dictionary to keep track of seen column names and their indices
  seen_columns = {}
  # Iterate through the original array
  for idx, column_name in enumerate(header):
      # If the column name is not in the seen_columns dictionary, it's the first occurrence
      if column_name not in seen_columns:
          unique_indices.append(idx)
          seen_columns[column_name] = idx
  return unique_indices

# Left join weather data to pheno data #
# return array must have same length as pheno array #
def left_join_by(df1,df2,header_df1,header_df2,mergeVars,exludeMissing=False):
    # mergeVars is a list []
    # Find clnidx of key variables to be joined by #
    keyvarIdxList1=[]
    keyvarIdxList2=[]
    for varidx,var in enumerate(mergeVars):
        for clnidx,cln in enumerate(header_df1):
            if var == cln:
                keyvarIdxList1.append(clnidx)
        for clnidx2,cln2 in enumerate(header_df2):
            if var == cln2:
                keyvarIdxList2.append(clnidx2)
    if len(mergeVars)>1:
        df1, header_df1,uniqueKey,filterHeader = appendMergeCol(df1, header_df1, keyvarIdxList1, mergeVars)
        df2, header_df2,uniqueKeySoil,filterHeader = appendMergeCol(df2, header_df2,keyvarIdxList2, mergeVars)
    else:
        uniqueKey=np.unique(df1[:,keyvarIdxList1[0]])
        filterHeader=mergeVars[0]
    for clnidx,cln in enumerate(header_df1):
      if cln == filterHeader:
          keyIdx1=clnidx
          break
    for clnidx,cln in enumerate(header_df2):
      if cln == filterHeader:
          keyIdx2=clnidx
          break
    # Filter dt2 for key variables of line in dt1 #
    jointDF=np.empty((len(df1),len(df1[0])+len(df2[0])),dtype=object)
    removeRowList = []
    listMissingLevels=[]
    for levelidx,level in enumerate(uniqueKey): # unique lat_long level of pheno df
        TFEnvList = df1[:,keyIdx1] == level
        filterLevelList=list(compress(range(len(TFEnvList)), TFEnvList))
        df1Level=df1[filterLevelList,]
        TFidxList=df2[:,keyIdx2]==level
        filteridxList=list(compress(range(len(TFidxList)), TFidxList))
        if len(filteridxList) > 1:
          raise Exception("Number of filtered lines is >1. Lines to be merged cannot be uniquely identified.")
        elif len(filteridxList) <1:
          if exludeMissing:
            removeRowList.extend(filterLevelList)
            listMissingLevels.append(level)
          else:
            jointDF[filterLevelList,len(df1[0]):len(jointDF[0])]=np.nan
            listMissingLevels.append(level)
        else:
          jointDF[filterLevelList,len(df1[0]):len(jointDF[0])]=df2[filteridxList,]
        jointDF[filterLevelList,0:len(df1[0])]=df1Level

    jointDF = np.delete(jointDF,removeRowList, axis=0)
    
    # Delet columns that are double #
    jointHeader = np.hstack((header_df1,header_df2))
    # Check which columns are duplicated #
    unique_indices = del_duplicated_col(jointHeader)
    
    # Delete duplicated columns #
    jointDF = jointDF[:,unique_indices]
    jointHeader = jointHeader[unique_indices]
    
    return jointDF, jointHeader, listMissingLevels #### check missings

def appendMergeCol(df, header_df, keyvarIdxList, mergeVars):
    str_split = mergeCol(df, colIdxList=keyvarIdxList, sep=",")
    uniqueKey=np.unique(str_split)
    filterHeader = "_".join(mergeVars)
    df = np.hstack((str_split, df))
    header_df = np.hstack((filterHeader, header_df))
    return df,header_df,uniqueKey,filterHeader


def find_missingCoor(coordinate_list,requested_coorDF):
    # Check how many coordinates are there and check which are missing #
    print("No of coordinates missing: "+str(len(coordinate_list) - len(requested_coorDF)))
    # Merge counts_df with requested_coorDF to find missing coordinates
    merged_df = requested_coorDF.merge(coordinate_list, on=['lat', 'long'], how='left', indicator=True)
    # Identify missing coordinates
    missing_coords = merged_df[merged_df['_merge'] == 'left_only']
    
    return missing_coords

def get_file_seperator(filepath):
    ext = os.path.splitext(filepath)[1]
    if ext == '.csv': sepcha = "," 
    else: sepcha = "\t"
    return sepcha

def read_file_toPandas(filepath, encodingC='utf-8-sig'):
    sepcha = get_file_seperator(filepath)
    df = pd.read_table(filepath, sep = sepcha , encoding = encodingC)
    return df

def read_concaternate_filelist(file_list):
    dfList = []
    for f in file_list:
        df = read_file_toPandas(f)
        dfList.append(df)
    df = pd.concat(dfList, axis=0, ignore_index=True)
    return df

def find_commonCol(df1,df2):
    common_columns = df1.columns.intersection(df2.columns)
    print(common_columns)
    return common_columns

def find_missingCol(df1,df2):
    diff_columns = df2.columns.difference(df1.columns)
    print('Cols hat are present only in df2')
    return diff_columns 

def generate_unique_random_strings(n, length=3):
    letters = string.ascii_lowercase
    unique_strings = set()
    
    while len(unique_strings) < n:
        random_string = ''.join(random.choices(letters, k=length))
        unique_strings.add(random_string)
    
    return list(unique_strings)

def translate_to_countryAbb(input_countries):
    # Country names will be tranlated to there respective short notation according to ISO 3166-1 #
    countries = {}
    for country in pycountry.countries:
        countries[country.name] = country.alpha_2
    codes = [countries.get(country, 'Unknown code') for country in input_countries]
    codes = list(map(lambda x: x.lower(), codes)) # turn into lower case
    return codes

def create_headerDict(header):
    # key = column name (string) and value = position index #
    header_dict = {value: index for index, value in enumerate(header)}
    return header_dict

def load_fileToArr(path):
    # Find file seperator #
    sepchar = get_file_seperator(path)
    # Reading the file into a NumPy array (all columns turned to float, categorical features and empty cells are read as nan) #
    arr = np.genfromtxt(path, delimiter=sepchar, encoding='utf-8', skip_header=1, dtype=np.float64)

    # Keep the header separately as list #
    with open(path, 'r', encoding='latin-1') as f:
        header = f.readline().strip().split(sepchar)
    return arr, header

def filter_pattern_clnNP(data, varClnIdx, pattern):
    # Extract cln to be filted #
    cln_oi = data[:, varClnIdx].astype(str)
    # Filter all rows that contain the pattern #
    if np.any(np.core.defchararray.find(cln_oi, pattern) != -1):
      data = data[
          np.core.defchararray.find(cln_oi, pattern) != -1
      ]
    return data


def check_data_orthogonality(group_indicies):
  # E.g. for calculating rel. values for multiple groups of entries it must be ensured 
  # sometimes that each group is consisting of the same number of entries
  unique_groups, counts = np.unique(group_indicies, return_counts=True)
  expected_count = counts[0]
  # Check if each unique group has the same count as the first group
  orthogonal = all(count == expected_count for count in counts)
  if orthogonal:
      print("Data is orthogonal: Each group has "+str(expected_count)+ " entries.")
  else:
      print("Data is not orthogonal: Groups have varying numbers of entries.")
  return orthogonal


def create_groupIdx(data, header, clnNames:list, orthoCheck=False):
    clnIndices = np.where(np.isin(header, clnNames))[0]
    # Pre-proc of columns - convert string to indices #
    processed_columns = np.empty((data.shape[0],len(clnIndices)))
    for idx, col_idx in enumerate(clnIndices):
        col_data = data[:, col_idx]
        # Check if the column data type is not numeric (e.g., string)
        if np.issubdtype(col_data.dtype, np.number):
            # Directly add numeric data to processed columns
            processed_columns[:,idx] = col_data
        else:
            # Convert non-numeric data to unique integer indices,
            # since all cln are in string format although int or float it will allways jump here
            _, col_indices = np.unique(col_data, return_inverse=True)
            processed_columns[:,idx] = col_indices            
    _, group_indices = np.unique(processed_columns, axis=0, return_inverse=True)
    # Check orthogonality of data groups #
    if orthoCheck:
      orthogonal = check_data_orthogonality(group_indices)
      if not orthogonal: 
        raise Exception("Unbalanced data. Some groups are larger/smaller then others. Relative values will refer to different reference groups.")  
    return group_indices


def create_group_splitData(layerDF, layer_header, target_cln, groupVar):
    diff_clnIdx = np.where(np.asarray(layer_header) == target_cln)[0]
    #_, group_indicesLayer = my_utils.find_uniqueGroups(layerDF,layer_header,groupCln_num,groupCln_str)
    group_indicesLayer = create_groupIdx(layerDF,layer_header,groupVar)
    # Calculate group wise median #
    # Step 1: Sort the indices
    sorted_indices = np.argsort(group_indicesLayer)
    # Step 2: Compute the sizes of each group and the cumulative sum, excluding the last element
    cumulative_sizes = np.cumsum(np.bincount(group_indicesLayer))[:-1] # end row indices of each group
    # Step 3: Extract, sort, and split the data for both columns at once
    sorted_data = layerDF[sorted_indices][:, diff_clnIdx] # contains only target cols for which median should be calculated
    split_data = np.split(sorted_data, cumulative_sizes)
    
    return group_indicesLayer,split_data,sorted_indices,cumulative_sizes

def remove_empty_dicts(dictionary):
    # List keys of any sub-dictionaries that are empty
    empty_keys = [key for key, value in dictionary.items() if isinstance(value, dict) and not value]
    # Remove these empty dictionaries
    for key in empty_keys:
        del dictionary[key]
    return dictionary

  
def save_outputJSON_fast(dict_allMaps, path, filename):
  def default(obj):
      if isinstance(obj, np.ndarray):
          return obj.tolist()  # Convert numpy arrays to lists
      if isinstance(obj, (np.float64, np.float32)):
          return float(obj)  # Convert numpy floats to Python float
      if isinstance(obj, (np.int64, np.int32)):
          return int(obj)  # Convert numpy integers to Python int
      raise TypeError("Object of type '%s' is not JSON serializable" % type(obj).__name__)
  
  # Serialize with orjson using a custom default function for numpy arrays
  try:
      json_bytes = orjson.dumps(dict_allMaps, default=default)
  except TypeError as e:
      print(e)
      return
  
  # Define the file path and write the output
  file_path = os.path.join(path, filename)
  with open(file_path, 'wb') as file:
      file.write(json_bytes)


def calculate_ranks(targetArr=np.array([[]]),group_indices=[],decimal_roundTarget=int):
  # Only works with float arrays (e.g. translated arr) #
  # Step 3: Initialize an array for ranks
  ranks = np.zeros_like(targetArr, dtype=float)
  # Step 4: Calculate ranks within each group and for each target column
  for group in np.unique(group_indices):
      for col in range(len(targetArr[0])):
          # Extract values for the current group and column
          group_mask = group_indices == group # bool output
          values = np.around(targetArr[group_mask, col].astype(float),decimals=decimal_roundTarget)
          ## Sort values and calculate ranks
          #sorted_indices = np.argsort(values) #why does this give the indices and not the sorted values?
          ## Using 'average' method for handling ties in ranks
          #ranks[group_mask,col] = np.argsort(sorted_indices) + 1
          ranks[group_mask, col] = rankdata(-values, method='dense') # -values to reverse the order and assigne rank 1 to the largest value and not to the smallest yield value
  return ranks