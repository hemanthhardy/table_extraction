from doctr.io import DocumentFile
from PIL import Image
from doctr.models import ocr_predictor
import os
import base64
import requests
from tqdm import tqdm
import json
import pandas as pd
import torch
import time
import numpy as np
import math
from doctr.models.detection import db_resnet50, fast_base
from doctr.models.recognition import crnn_mobilenet_v3_large
import re
device = 'cuda' if torch.cuda.is_available() else 'cpu'
os.environ["USE_TF"] = '1'

#db_resnet50
#fast_base
ocr_model = ocr_predictor('fast_base', 'crnn_mobilenet_v3_large', pretrained=True, assume_straight_pages=True,det_bs=8, reco_bs=1024,
                        preserve_aspect_ratio=True, straighten_pages=False, resolve_lines=True)    
ocr_model = ocr_model.to(device)

# det_model = fast_base(pretrained=False)
# reco_model = crnn_mobilenet_v3_large(pretrained=False)

# ocr_model = ocr_predictor(det_model, reco_model, pretrained=False, assume_straight_pages=True,det_bs=8, reco_bs=1024,
#                         preserve_aspect_ratio=True, straighten_pages=False, resolve_lines=True)    
# ocr_model = ocr_model.to(device)

# Load full pipeline weights
# state_dict = torch.load("doctr_ocr_pipeline.pt", map_location=device)
# ocr_model.load_state_dict(state_dict)
# ocr_model = ocr_model.to(device)
# ocr_model.eval()

def compute_iou_y(line_a, line_b):
    inter = max(0, min(line_a['y1'], line_b['y1']) - max(line_a['y0'], line_b['y0']))
    union = max(line_a['y1'], line_b['y1']) - min(line_a['y0'], line_b['y0'])
    iou_y = inter / union if union > 0 else 0
    return iou_y

def merge_lines_by_iou(all_lines, iou_thresh=0.7):
    i = 0
    while i < len(all_lines):
        line_a = all_lines[i]
        j = i + 1
        while j < len(all_lines):
            line_b = all_lines[j]
            iou_y = compute_iou_y(line_a, line_b)
            if iou_y > 0.7:
                # print(i,j, 'interset more than 70%')
                # merge line_b into line_a
                line_a['words'] += line_b['words']
                # pop the merged line
                all_lines.pop(j)
            else:
                j += 1
        i += 1

    return all_lines

def doctr_to_dynamic_layout_text(doctr_output, image_path, canvas_width=120,y_threshold=0.05):
    """
    Reconstructs OCR text layout based on Doctr output using the original image size.
    """
    # Load original image to get true width/height
    with Image.open(image_path) as img:
        orig_w, orig_h = img.size

    page = doctr_output['pages'][0]
    page_w, page_h = page['dimensions']  # Doctr normalized dims

    word_entries = []
    all_lines_text = []
    # Build list of words with real image coordinates
        # Flatten all words with their positions
    for block in page.get("blocks", []):
        for line in block.get("lines", []):
            for word in line.get("words", []):
                # Calculate y-center of word
                y_top = word['geometry'][0][1]
                y_bottom = word['geometry'][1][1]
                y_center = (y_top + y_bottom) / 2
                x_left = word['geometry'][0][0]

                word_entries.append((y_center, x_left, word['value']))

    # Sort by vertical position - sorting by line wise
    word_entries.sort(key=lambda x: x[0])

    # Group by y-center proximity
    grouped_lines = []
    current_line = []
    last_y = None
    grouped_geometry_lines = []
    for entry in word_entries:
        y, x, word = entry
        # print(y)
        if last_y is None or abs(y - last_y) <= y_threshold: ## untill the all words in the current line is added as group
            current_line.append((x, word))
        else: #once last word of the line is added, this else condition will execute
            # Sort line by x and add
            current_line.sort() ## got sorted words in the current line.
            line_text = " ".join(w for _, w in current_line)
            grouped_lines.append(line_text)
            grouped_geometry_lines.append(current_line)
            current_line = [(x, word)] ## current line is added with new word(this loop)
        last_y = y

    # Add final line
    if current_line:
        current_line.sort()
        line_text = " ".join(w for _, w in current_line)
        grouped_lines.append(line_text)
        grouped_geometry_lines.append(current_line)
    text_lines = "\n".join(grouped_lines)

    print('No of lines :',len(grouped_lines),'\nText:\n',text_lines)
    canvas_height = len(grouped_lines)
    # Create ASCII canvas
    canvas = [[' ' for _ in range(canvas_width)] for _ in range(canvas_height)]

    for row, line_words in enumerate(grouped_geometry_lines,start=0):
        for word in line_words:
            col = int(math.floor(word[0] * canvas_width))
            # print(word[0],orig_w,canvas_width)
            # print(col)

            for idx, char in enumerate(word[1]):
                if 0 <= row < canvas_height and 0 <= col + idx < canvas_width:
                    canvas[row][col + idx] = char
    # Construct final layout-preserving text
    final_text = '\n'.join(
        ''.join(row).rstrip() for row in canvas if any(c != ' ' for c in row)
    )
    print('\nPage layout: \n',final_text)
    return (final_text,text_lines,word_entries)

def get_structed_ocr_data(image_path,only_ocr_output=False):
    # doc = DocumentFile.from_images("output_images/page_2.png")
    doc = DocumentFile.from_images(image_path)
    start_time = time.time()
    result = ocr_model(doc)
    json_output = result.export()
    if only_ocr_output==True:
        return json_output
    print('OCR time taken : ', time.time()-start)


def auto_split_space_table(text_layout, space_threshold=0.99):
    # Read lines
    lines = [line.rstrip("\n") for line in text_layout.splitlines() if line.strip()]
    max_len = max(len(line) for line in lines)
    
    # Create a boolean array: True if space, False otherwise
    mask = np.zeros((len(lines), max_len), dtype=bool)
    for i, line in enumerate(lines):
        for j, ch in enumerate(line.ljust(max_len)):
            mask[i, j] = (ch == ' ')
    
    # Fraction of lines having space at each column position
    # print(mask)
    # print(mask.shape)
    space_ratio = mask.mean(axis=0)
    # print(space_ratio)
    
    # Find split indices where there's a long run of spaces
    split_indices = np.where(space_ratio > space_threshold)[0]
    print(split_indices)
    # Group consecutive indices into ranges (for continuous space blocks)
    splits = []
    current = []
    for idx in split_indices:
        if not current or idx == current[-1] + 1:
            current.append(idx)
        else:
            splits.append(current)
            current = [idx]
    if current:
        splits.append(current)
    # print(splits)
    # Split boundaries (start index of each gap)
    boundaries = [min(s) for s in splits]
    # print(boundaries)
    # Split lines based on detected boundaries
    table = []
    for line in lines:
        cols = []
        prev = 0   # previous boundary 'idx' it means ---  'prev' to 'b' == boundary (n) to boundary(n+1)
        for b in boundaries:
            cols.append(line[prev:b].strip())
            prev = max(b, prev)
        cols.append(line[prev:].strip())
        table.append(cols)
    
    # Convert to DataFrame for easy handling
    df = pd.DataFrame(table)
    df.columns = df.iloc[0]
    df = df[1:]
    df = df.reset_index(drop=True)
    json_data = df.to_dict(orient='records')
    # print(df)
    # return json_data
    return df

def check_words_present(orig_list,check_words,match_threshold=80):
    # print('===============\n',type(check_words),'\n',type(orig_list))
    set1 = set(orig_list)
    set2 = set(check_words)
    common_words = set1.intersection(set2)
    # print(set1,set2,common_words)
    match_percent = (len(common_words)/len(set2))*100
    if  match_percent > match_threshold:
        return True
    return False   
    # for idx, line in enumerate(string_content.split('\n'),start=0):
    #     match_count = 0
    #     for w in check_words:
    #         if w in line:
    #             match_count+=1
    #     if match_count/len(check_words)*100 >match_percent:
    #         return True
    # return False

def auto_split_space_merge_table(text_layout, word_entries, multi_line_threshold=0.05, space_threshold=0.99):  # y_threshold == multi_line_threshold
    # Read lines
    lines = [line.rstrip("\n") for line in text_layout.splitlines() if line.strip()]
    lines.append
    # print('\n###############',lines,'################\n')
    max_len = max(len(line) for line in lines)
    
    # Create a boolean array: True if space, False otherwise
    mask = np.zeros((len(lines), max_len), dtype=bool)
    for i, line in enumerate(lines):
        for j, ch in enumerate(line.ljust(max_len)):
            mask[i, j] = (ch == ' ')
    
    # Fraction of lines having space at each column position
    # print(mask)
    # print(mask.shape)
    space_ratio = mask.mean(axis=0)
    # print(space_ratio)
    
    # Find split indices where there's a long run of spaces
    split_indices = np.where(space_ratio > space_threshold)[0]
    # print(split_indices)
    # Group consecutive indices into ranges (for continuous space blocks)
    splits = []
    current = []
    for idx in split_indices:
        if not current or idx == current[-1] + 1:
            current.append(idx)
        else:
            splits.append(current)
            current = [idx]
    if current:
        splits.append(current)
    # print(splits)
    # Split boundaries (start index of each gap)
    boundaries = [min(s) for s in splits]
    # print(word_entries)

    # Group by y-center proximity
    grouped_lines = []
    current_line = []
    last_y = None
    grouped_geometry_lines = []
    current_line_words =[]
    current_line_text = None
    layout_y_window_end = 0
    line_block_list = []
    merged_table = []
    for entry in word_entries:
        y, x, word = entry
        # print(y)
        if last_y is None or abs(y - last_y) <= multi_line_threshold: ## untill the all words in the current line is added as group
            current_line.append((y, x, word))
            current_line_words.append(word)
        else: #once last word of the line is added, this else condition will execute
            # Sort line by x and add
            # threshold == 0.01 within the current line
            current_line.sort(key=lambda x: x[1]) ## got sorted words in the current line.
            grouped_geometry_lines.append(current_line)
            current_line_text = " ".join(current_line_words)
            current_line_words = []
            current_line_words.append(word)
            current_line = [(y, x, word)] ## current line is added with new word(this loop)
            ### ------------------------- process each current line as a text layout 

            c = False    # consecutive match condition, c= False means break in the match- look for next line started
            # print('\n-----',lines,'-----\n')
            # for line in lines:
            layout_y_window_start = layout_y_window_end
            # print('11111111111111',current_line_text)
            while layout_y_window_end < len(lines):
                # print('\n2222222222222222222222')
                words_list = re.sub('\s+', ' ', lines[layout_y_window_end]).strip().split(' ')
                matched = check_words_present(current_line_text.split(' '),words_list,match_threshold=80)
                if matched:
                    if not c:
                        layout_y_window_start = layout_y_window_end
                        c = True
                    # print('\n$$$$$$$$$$$$$$$$$$$$$$$$',words_list,'--------------', current_line_text)           

                else:
                    if c:
                        c = False
                        layout_y_window_end -=1
                    break  
                layout_y_window_end +=1 
 
            line_block = '\n'.join(lines[layout_y_window_start:layout_y_window_end+1])
            layout_y_window_end +=1  
            # print(line_block,'\n---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n')             
            # line_block_list.append(line_block)
            table = []
            # print(type(line_block),len(line_block))
            for line in line_block.split('\n'):
                # print(type(line),len(line))
                cols = []
                prev = 0   # previous boundary 'idx' it means ---  'prev' to 'b' == boundary (n) to boundary(n+1)
                for b in boundaries:
                    cols.append(line[prev:b].strip())
                    prev = max(b, prev)
                cols.append(line[prev:].strip())
                table.append(cols)
            # print(table,'\n',len(table))
            merged_cols = [' '.join(filter(None,col)) for col in zip(*table)]
            print('\n==================================================\n',merged_cols,'\n',len(merged_cols))
            merged_table.append(merged_cols)
        last_y = y
    # Add final line
    if current_line:
        current_line.sort(key=lambda x: x[1]) ## got sorted words in the current line.
        grouped_geometry_lines.append(current_line)
        current_line_text = " ".join(current_line_words)
        c = False    # consecutive match condition, c= False means break in the match- look for next line started
        # print('\n-----',lines,'-----\n')
        # for line in lines:
        layout_y_window_start = layout_y_window_end
        # print('11111111111111',current_line_text)
        while layout_y_window_end < len(lines):
            # print('\n2222222222222222222222')
            words_list = re.sub('\s+', ' ', lines[layout_y_window_end]).strip().split(' ')
            matched = check_words_present(current_line_text.split(' '),words_list,match_threshold=80)
            if matched:
                if not c:
                    layout_y_window_start = layout_y_window_end
                    c = True
                # print('\n$$$$$$$$$$$$$$$$$$$$$$$$',words_list,'--------------', current_line_text)           

            else:
                if c:
                    c = False
                    layout_y_window_end -=1
                break  
            layout_y_window_end +=1 

        line_block = '\n'.join(lines[layout_y_window_start:layout_y_window_end+1])
        layout_y_window_end +=1  
        # print(line_block,'\n---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------\n')             
        # combined_row = df.astype(str).agg(' || '.join)
        table = []
        for line in line_block.split('\n'):
            cols = []
            prev = 0   # previous boundary 'idx' it means ---  'prev' to 'b' == boundary (n) to boundary(n+1)
            for b in boundaries:
                cols.append(line[prev:b].strip())
                prev = max(b, prev)
            cols.append(line[prev:].strip())
            table.append(cols)
        # print(table,'\n',len(table))
        merged_cols = [' '.join(filter(None,col)) for col in zip(*table)]
        print('\n==================================================\n',merged_cols,'\n',len(merged_cols))
        merged_table.append(merged_cols)

    # Convert to DataFrame for easy handling
    df = pd.DataFrame(merged_table)
    df.columns = df.iloc[0]
    df = df[1:]
    df = df.reset_index(drop=True)
    json_data = df.to_dict(orient='records')
    # print(df)
    # return json_data
    return df

def doctr_get_ocr_output(image_path):
    # image_path = 'tables_ocr_samples/Transaction.jpg'.format(str(i))
    start = time.time()
    ocr_output = get_structed_ocr_data(image_path,only_ocr_output=True)
    print("Time taken : ", time.time()-start)
    return ocr_output
def get_ocr2_text_layout(ocr_data,image_path,canvas_width=100,y_threshold=0.05):
    # plot_doctr_geometry(image_path, ocr_data)
    text_layout = doctr_to_dynamic_layout_text(ocr_data, image_path, canvas_width,y_threshold)
    return text_layout

def textlayout2_json(text_layout):
    # print(text_layout)
    # Usage:
    json_data = auto_split_space_table(text_layout)
    # print(json_data)
    return json_data
def textlayout2_merge_json(text_layout,word_entries,multi_line_threshold):
    # print(text_layout)
    # Usage:
    json_data = auto_split_space_merge_table(text_layout, word_entries,multi_line_threshold)
    # print(json_data)
    return json_data

def remove_line(text_layout,text_lines,check_words):

    i = len(text_layout.split('\n'))-1
    lines = text_layout.split('\n')
    while i > -1:
        for w in check_words:
            if w in lines[i]:
                lines.pop(i)
                break
        print('\n'.join(lines))
        i-=1
    return '\n'.join(lines)


def join_words(text_layout,w1,w2,start=0,instance=1):
    count = 0
    while count < instance:
        w1_index = text_layout.find(w1,start)
        start = w1_index+5
        count+=1
    w2_index = text_layout.find(w2,w1_index)
    word = w1+w2
    print('Word _ index : ',w1_index,w2_index, w1,w2, w1_index-w2_index)
    if w1_index !=-1 and w2_index !=1 and abs(w1_index-w2_index) < 20:  # w1 and w2 index must be closer(less that 30 chars) else not merge
        print('Word _ index : ',w1_index,w2_index, w1,w2)
        len2_replace = w2_index+len(w2)-w1_index
        replace_w = word + (len2_replace-len(word) if len2_replace-len(word) > 0 else 0)*' '
        # print('word_idxs : ',w1_index,w2_index,'replacearea_len , word_len: ',len2_replace,len(word),replace_w)  ## print to debug - much needed..
        text_layout = text_layout[:w1_index]+ replace_w + text_layout[w1_index+len(replace_w):]
    return text_layout
def move_word(text_layout,word,move=0,start=0):
    w1_index = text_layout.find(word,start)
    if w1_index !=-1:
        replace_w = (abs(move) if move > 0 else 0)*' ' + word + (abs(move) if move < 0 else 0)*' '
        len2_replace = len(replace_w)
        if move < 0 and w1_index+move > 0:
            w1_index +=move  ## move is -ve here always
        # print('word_idxs : ',w1_index,w2_index,'replacearea_len , word_len: ',len2_replace,len(word),replace_w)  ## print to debug - much needed..
        text_layout = text_layout[:w1_index]+ replace_w + text_layout[w1_index+len(replace_w):]
    return text_layout


def find_header_line(text_layout,check_words):
    for idx, line in enumerate(text_layout.split('\n'),start=0):
        match_count = 0
        for w in check_words:
            if w in line:
                match_count+=1
        if match_count/len(check_words)*100 >50:
            break
    if idx<len(text_layout.split('\n')):
        text_layout = '\n'.join(text_layout.split('\n')[idx:])
    return text_layout

def find_table_bottom(text_layout,text_lines,clear_words):
    bottom_line_idx = None
    for idx, line in enumerate(reversed(text_lines.split('\n'))):
        print(len(line), line)
        if len(line)<7 or [i for i in clear_words if i in line] != []:
            bottom_line_idx = idx
        else:
            break
    if bottom_line_idx is not None:
        text_layout = '\n'.join(text_layout.split('\n')[:-(bottom_line_idx+1)])
        # print(bottom_line_idx+1)
    return text_layout

def find_right_margin(text_layout,text_lines,clear_words):
    # clear_words = [s[::-1] for s in clear_words] # reserving the word chars in the list
    right_margin_idx = 10000
    for idx, line in enumerate(text_layout.split('\n')):
        for w in clear_words:
            w1_index = line.find(w)
            # print('right margin : ',right_margin_idx)
            if w1_index >1:
                right_margin_idx = min(w1_index,right_margin_idx)
    if right_margin_idx != 10000:
        text_layout = '\n'.join([i[:right_margin_idx] for i in text_layout.split('\n')])
    return text_layout

def merge_df_columns(df,col_name,merge='right'):
    column_names_list = df.columns.tolist()
    start_idx = df.columns.get_loc(col_name)
    end_idx = start_idx
    if merge == 'right':
        if end_idx+1 < len(column_names_list):
            end_idx+=1
            while column_names_list[end_idx] =='':
                if end_idx+1 < len(column_names_list):
                    end_idx+=1
                else:
                    break
            if start_idx < end_idx:
                df[col_name] = df.iloc[:,start_idx:end_idx].apply(lambda x: ' '.join(x.dropna().astype(str)),axis=1)
    elif merge == 'left':
        if start_idx-1 > -1:
            start_idx-=1
            while column_names_list[start_idx] =='':
                if start_idx-1 > -1:
                    start_idx-=1
                else:
                    break
            if start_idx < end_idx:
                df[col_name] =  df.iloc[:,start_idx:end_idx].apply(lambda x: ' '.join(x.dropna().astype(str)),axis=1)
    else:
        print('ERROR : Incorrect mergeside argument given, either "right or "left"...')
    return df


def get_transaction_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)
    canvas_width = 350
    text_layout,text_lines = get_ocr2_text_layout(ocr_output,image_path,canvas_width,y_threshold=0.02)
    # print('raw - text : ',text_layout,'\n-------------\n')
    ## eleminate lines -------------------------------------
    check_words = ['Created','Date','CPT4','Deductible','Reason', 'Credit','Tooth','Surface','Tot']
    text_layout = find_header_line(text_layout,check_words)
    clear_words = ['Close']   ## give in words from bottom line order - one word for each line
    text_layout = find_table_bottom(text_layout,text_lines,clear_words)
    ### -----------------------------------------------------
    print('raw - text1 : \n',text_layout,'\n-------------\n')

    ## join words
    text_layout = join_words(text_layout,'Transaction','Notes',50)
    text_layout = join_words(text_layout,'Svc','Date')
    text_layout = join_words(text_layout,'Tracking','Desc')
    text_layout = join_words(text_layout,'SIM','Description')
    # text_layout = join_words(text_layout,'Amount','Type')
    print('raw - text2 : \n',text_layout,'\n-------------\n')

    text_layout = move_word(text_layout,'CPT4',move=-7)  ## -ve value --> move left, +ve value moves right
    ## text_layout to table to json
    print('raw - text3 : \n',text_layout,'\n-------------\n')
    # df = textlayout2_json(text_layout)
    df = textlayout2_json(text_layout)  # same as y_threshold in get_ocr2_text_layout() function

    column_names_list = df.columns.tolist()
    df_selected = df[['Created','SvcDate', 'SIMDescription','CPT4', 'Qty', 'Amount', 'Type', 'Deductible', 'TrackingDesc', 'TransactionNotes', 'Reason', 'Tooth', 'Surface', 'Quadran', 'Bas', 'Tot']]
    # df_selected = df[['Created','SvcDate', 'SIMDescription','CPT4', 'Qty', 'AmountType', 'Deductible', 'TrackingDesc', 'TransactionNotes', 'Reason', 'Tooth', 'Surface', 'Quadran', 'Bas', 'Tot']]

    # print(df_selected)
    # select column +2 to 'Tot' column
    Tot_column_idx = df.columns.get_loc('Tot')
    try:
        df_selected['Resub#'] = df.iloc[:,Tot_column_idx+2]
    except Exception as e:
        df_selected['Resub#'] = ''
        print('Error in adding the column Resub#:  ', e)
    # print(df_selected)
    df_selected = df_selected.rename(columns={
        'Created': 'Created',
        'SvcDate': 'Svc Date',
        'SIMDescription': 'SIM Description',
        'CPT4' : 'CPT4',
        'Qty' : 'Qty',
        'Amount' : 'Amount',
        'Type' : 'Type',
        'Deductible' : 'Deductible',
        'TrackingDesc' : 'Tracking Desc',
        'TransactionNotes' : 'Transaction notes',
        'Reason' : 'Reason',
        'Tooth' : 'Tooth',
        'Surface' : 'Surface',
        'Quadran' : 'Quadran',
        'Bas' : 'Bas',
        'Tot' : 'Tot',
        'Resub#' : 'Resub#'
        })
    return df_selected

def get_encounter_details_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)
    # print(ocr_output)

    canvas_width = 380
    text_layout,text_lines = get_ocr2_text_layout(ocr_output,image_path,canvas_width)
    # print('raw - text : ',text_layout,'\n-------------\n')
    ## eleminate lines -------------------------------------
    check_words = ['Source','Type','Task','Subject']
    text_layout = find_header_line(text_layout,check_words)
    # text_layout = find_table_bottom(text_layout)
    ### -----------------------------------------------------

    ## join words
    text_layout = join_words(text_layout,'Source','Type')
    text_layout = join_words(text_layout,'Source','Nbr',30)
    text_layout = join_words(text_layout,'Task','Type')
    text_layout = join_words(text_layout,'Assigned','To')
    text_layout = join_words(text_layout,'Due','Date')
    text_layout = join_words(text_layout,'Start','Date')
    ## Find the column name with combination - fuzzy search like
    df = textlayout2_json(text_layout)
    column_names_list = df.columns.tolist()
    # print('Column names list : ', df.columns.tolist())
    tasktype = [i for i in column_names_list if 'TaskType' in i][0]
    ## Select desired columns
    df_selected = df[['SourceType', 'SourceNbr', tasktype, 'Subject','Status', 'Priority', 'AssignedTo', 'DueDate']]
    Tot_column_idx = df.columns.get_loc('DueDate')
    try:
        df_selected['StartDate'] = df.iloc[:,Tot_column_idx+1]
    except Exception as e:
        df_selected['StartDate'] = ''
        print('Error in adding the column Resub#:  ', e)
    # print('Column names list : ', df_selected.columns.tolist())
    df_selected = df_selected.rename(columns={
        'SourceType': 'Source Type',
        'SourceNbr': 'Source Nbr',
        tasktype: 'Task Type',
        'Subject' : 'Subject',
        'Status' : 'Status',
        'Priority' : 'Priority',
        'AssignedTo' : 'Assigned To',
        'DueDate' : 'Due Date'
        })
    return df_selected

def get_encounter_claim_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)

    canvas_width = 160
    text_layout,text_lines = get_ocr2_text_layout(ocr_output,image_path,canvas_width)
    # print('Text lines:\n',text_lines)
    # print('raw - text1 : \n',text_layout,'\n-------------\n')
    ## eleminate lines -------------------------------------
    check_words = ['Claim','Type','Payer','Print']
    text_layout = find_header_line(text_layout,check_words)
    # print('raw - text2 : \n',text_layout,'\n-------------\n')

    clear_words = ['PM']   ## give in words from bottom line order - one word for each line
    text_layout = find_table_bottom(text_layout,text_lines,clear_words)
    ### -----------------------------------------------------
    # print('raw - text3 : \n',text_layout,'\n-------------\n')

    ## join words
    text_layout = join_words(text_layout,'Claim','Type')
    text_layout = join_words(text_layout,'Create','Date')
    text_layout = join_words(text_layout,'Ack','Status')
    text_layout = join_words(text_layout,'Copy','Print')
    print('raw - text4 : \n',text_layout,'\n-------------\n')
    ## text_layout to table to json
    df = textlayout2_json(text_layout)
    column_names_list = df.columns.tolist()
    # print('Column names list : ', column_names_list)
    payer = [i for i in column_names_list if 'Payer' in i or 'Insured' in i][0]
    # print(payer)
    # print(df)
    df_selected = df[['ClaimType',payer,'CreateDate', 'Form', 'Status', 'Process', 'AckStatus', 'CPT4']]
    # print('\n\n',df)
    df_selected = df_selected.rename(columns={
        'ClaimType': 'Claim Type',
        payer : 'Payer-Insured/Process Date/Copy Print',
        'CreateDate': 'Created Date',
        'Form' : 'Form',
        'Status' : 'Status',
        'Process' : 'Process',
        'AckStatus' : 'Ack Status',
        'CPT4' : 'CPT4',
        })
    return df_selected

def get_grs_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)
    # print(ocr_output)

    canvas_width = 300
    text_layout,text_lines,word_entries = get_ocr2_text_layout(ocr_output,image_path,canvas_width,y_threshold=0.01)
    ## eleminate lines -------------------------------------
    check_words = ['Output']
    text_layout = find_header_line(text_layout,check_words)
    # text_layout = find_table_bottom(text_layout)
    ### -----------------------------------------------------

    ## join words
    # text_layout = join_words(text_layout,'Source','Type')
    # text_layout = join_words(text_layout,'Source','Nbr',30)
    # text_layout = join_words(text_layout,'Task','Type')
    # text_layout = join_words(text_layout,'Assigned','To')
    # text_layout = join_words(text_layout,'Due','Date')
    # text_layout = join_words(text_layout,'Start','Date')
    ## Find the column name with combination - fuzzy search like
    print('raw - text : ',text_lines,'\n-------------\n')
    print('raw - text : ',text_layout,'\n-------------\n')
    df = textlayout2_merge_json(text_layout,word_entries,multi_line_threshold=0.05)
    column_names_list = df.columns.tolist()
    print(df)
    # print('Column names list : ', df.columns.tolist())
    tasktype = [i for i in column_names_list if 'TaskType' in i][0]
    ## Select desired columns
    df_selected = df[['Notes', 'SourceNbr', tasktype, 'Subject','Status', 'Priority', 'AssignedTo', 'DueDate']]
    Tot_column_idx = df.columns.get_loc('DueDate')
    try:
        df_selected['StartDate'] = df.iloc[:,Tot_column_idx+1]
    except Exception as e:
        df_selected['StartDate'] = ''
        print('Error in adding the column Resub#:  ', e)
    # print('Column names list : ', df_selected.columns.tolist())
    df_selected = df_selected.rename(columns={
        'SourceType': 'Source Type',
        'SourceNbr': 'Source Nbr',
        tasktype: 'Task Type',
        'Subject' : 'Subject',
        'Status' : 'Status',
        'Priority' : 'Priority',
        'AssignedTo' : 'Assigned To',
        'DueDate' : 'Due Date'
        })
    return df_selected


def get_grs_primesuit_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)
    # print(ocr_output)

    canvas_width = 300
    text_layout,text_lines,word_entries = get_ocr2_text_layout(ocr_output,image_path,canvas_width,y_threshold=0.01)
    ## eleminate lines -------------------------------------
    check_words = ['Proc','Mod','Charge','DOS']
    text_layout = find_header_line(text_layout,check_words)

    remove_line_words = ['Everence','Medicare','Patient']
    text_layout = remove_line(text_layout,text_lines,remove_line_words)
    # text_layout = find_table_bottom(text_layout)
    ### -----------------------------------------------------

    ## join words
    # text_layout = join_words(text_layout,'Source','Type')
    # text_layout = join_words(text_layout,'Source','Nbr',30)
    # text_layout = join_words(text_layout,'Task','Type')
    # text_layout = join_words(text_layout,'Assigned','To')
    # text_layout = join_words(text_layout,'Due','Date')
    # text_layout = join_words(text_layout,'Start','Date')
    ## Find the column name with combination - fuzzy search like
    print('raw - textlines : \n',text_lines,'\n-------------\n')
    print('raw - textlayout : \n',text_layout,'\n-------------\n')
    df = textlayout2_json(text_layout)
    column_names_list = df.columns.tolist()
    print(df)
    # print('Column names list : ', df.columns.tolist())
    tasktype = [i for i in column_names_list if 'TaskType' in i][0]
    ## Select desired columns
    df_selected = df[['Notes', 'SourceNbr', tasktype, 'Subject','Status', 'Priority', 'AssignedTo', 'DueDate']]
    Tot_column_idx = df.columns.get_loc('DueDate')
    try:
        df_selected['StartDate'] = df.iloc[:,Tot_column_idx+1]
    except Exception as e:
        df_selected['StartDate'] = ''
        print('Error in adding the column Resub#:  ', e)
    # print('Column names list : ', df_selected.columns.tolist())
    df_selected = df_selected.rename(columns={
        'SourceType': 'Source Type',
        'SourceNbr': 'Source Nbr',
        tasktype: 'Task Type',
        'Subject' : 'Subject',
        'Status' : 'Status',
        'Priority' : 'Priority',
        'AssignedTo' : 'Assigned To',
        'DueDate' : 'Due Date'
        })
    return df_selected


def get_remitance_details_table_data(image_path):
    ocr_output = doctr_get_ocr_output(image_path)
    # print(ocr_output)

    canvas_width = 280
    text_layout,text_lines,word_entries = get_ocr2_text_layout(ocr_output,image_path,canvas_width,y_threshold=0.0)
    ## eleminate lines -------------------------------------
    check_words = ['Payment']
    text_layout = find_header_line(text_layout,check_words)

    clear_words = ['Items','per','page']   ## give in words from bottom line order - one word for each line
    text_layout = find_table_bottom(text_layout,text_lines,clear_words)

    ## join words
    text_layout = join_words(text_layout,'Org','Name')
    text_layout = join_words(text_layout,'Payment','Method')
    text_layout = join_words(text_layout,'Payment','Reference',instance=2)
    text_layout = join_words(text_layout,'Issued','Date')
    text_layout = join_words(text_layout,'Invoice','No')
    text_layout = join_words(text_layout,'Claim','No')
    text_layout = join_words(text_layout,'Customer','Name')

    ## Find the column name with combination - fuzzy search like
    print('raw - text1 :\n ',text_lines,'\n-------------\n')
    print('raw - text2 :\n',text_layout,'\n-------------\n')

    clear_words_rightside = ['View','Documents','Remittance']   ## give in words from bottom line order - one word for each line
    text_layout = find_right_margin(text_layout,text_lines,clear_words_rightside)
    print('raw - text3 :\n',text_layout,'\n-------------\n')
    ### -----------------------------------------------------

    df = textlayout2_merge_json(text_layout,word_entries,multi_line_threshold=0.03)
    column_names_list = df.columns.tolist()
    print(df)
    # print(df)
    print('Column names list : ', df.columns.tolist())
    column_name_2extract = ['OrgName', 'IssuedDate','InvoiceNo', 'ClaimNo', 'CustomerName', 'Amount','Status','Comments']
    if len(set(column_name_2extract) & set(column_names_list)) < 8:
        second_row_content =  df.iloc[1].tolist()
        print(second_row_content)
        first_row_content = df.iloc[0].tolist()
        if 'Method' in second_row_content:
            result_list = [str(column_names_list[i]) + str(first_row_content[i]) + str(second_row_content[i]) for i in range(min(len(column_names_list), len(first_row_content)))]
            df.columns = result_list
            df = df.iloc[2:,:]
        else:
            result_list = [str(column_names_list[i]) + str(first_row_content[i]) for i in range(min(len(column_names_list), len(first_row_content)))]
            df.columns = result_list
            df = df.iloc[1:,:]

    df = merge_df_columns(df,col_name='OrgName',merge='right')
    df = merge_df_columns(df,col_name='CustomerName',merge='right')
    df = merge_df_columns(df,col_name='Comments',merge='right')

    column_names_list = df.columns.tolist()
    print('Column names list : ', df.columns.tolist())

    tasktype = [i for i in column_names_list if 'Reference' in i][0]
    ## Select desired columns
    df_selected = df[['OrgName', 'PaymentMethod', tasktype, 'IssuedDate','InvoiceNo', 'ClaimNo', 'CustomerName', 'Amount','Status','Comments']]
    # print('Column names list : ', df_selected.columns.tolist())
    df_selected = df_selected.rename(columns={
        'OrgName': 'Org Name',
        'PaymentMethod': 'Payment Method',
        tasktype: 'Payment Reference #',
        'IssueDate' : 'Issue Date',
        'InvoiceNo' : 'Invoice No',
        'ClaimNo' : 'Claim No',
        'CustomerName' : 'Customer Name',
        'Amount' : 'Amount',
        'Status' : 'Status',
        'Comments' : 'Comments'        
        })
    return df_selected


### ----------------------------------------- to run a single image --------------------------------------------------------------------
# image_path = 'tables_ocr_samples/copy/Transaction/t9.jpg'
# image_path = 'tables_ocr_samples/copy/Encounter_Details/t10.jpg'   # working fine
# image_path = 'tables_ocr_samples/copy/Encounter_claim/t8.jpg'   # working fine
# image_path = 'tables_ocr_samples/multi-lines/t6.jpg'
image_path = 'tables_ocr_samples/multi-lines/t10.jpg'


# df = get_grs_table_data(image_path)
# df = get_grs_primesuit_table_data(image_path)
# df = get_transaction_table_data(image_path)
# df = get_encounter_details_table_data(image_path)  # working fine
# df = get_encounter_claim_table_data(image_path)   #working fine
df = get_remitance_details_table_data(image_path)


print(df)
# combined_row = df.astype(str).agg(' || '.join)
# combined_df = pd.DataFrame([combined_row])
# print(combined_df)
# combined_df.to_csv('combined_output.csv', index=False)
# ------------------------------------------------------------------------------------------------------------------------

# # Folder containing images
# table = 'remitance'   # 'transaction' or 'claim' or 'details'
# # input_folder = "tables_ocr_samples/test-output/Encounter_claim"
# input_folder =  'tables_ocr_samples/multi-lines/'
# # input_folder = "tables_ocr_samples/test-output/Transaction"

# output_folder = input_folder

# # Make sure output folder exists
# os.makedirs(output_folder, exist_ok=True)

# # Loop through all image files
# # print('started...')
# for filename in os.listdir(input_folder):
#     # print(filename)
#     if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
#         image_path = os.path.join(input_folder, filename)
#         print(image_path)
#         # ---- Process image here and get DataFrame ----
#         # Example placeholder for your logic
#         # df = process_image(image_path)   # your own function returning a DataFrame
        
#         # Get the base name (without extension)
#         base_name = os.path.splitext(filename)[0]
        
#         # Output CSV file path
#         csv_path = os.path.join(output_folder, f"{base_name}.csv")
#         if table == 'transaction':
#             df = get_transaction_table_data(image_path)
#         elif table == 'claim':
#             df = get_encounter_claim_table_data(image_path)   #working fine
#         elif table == 'details':
#             df = get_encounter_details_table_data(image_path)  # working fine
#         elif table == 'remitance':
#             df = get_remitance_details_table_data(image_path)
#         else:
#             print("Invalid table process name ............")
#         # combined_row = df.astype(str).agg(' || '.join)
#         # combined_df = pd.DataFrame([combined_row])
#         # combined_df.to_csv(csv_path, index=False)
#         df.to_csv(csv_path, index=False)
        
#         print(f"✅ Saved: {csv_path}")
