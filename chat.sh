#!/bin/bash

# 1. Configuration
API_URL="http://192.168.0.60:8888/v1/chat/completions"
MODEL="deepseek-v4-flash-0731"

# 2. Initialize conversation history as an array
HISTORY='[{"role":"system","content":"You are a helpful AI assistant."}]'

echo -e "\e[1;36m⚡ Interactive Curl Chat Active (DeepSeek-V4-Flash + DSpark) ⚡\e[0m"
echo -e "Type \e[1;31mexit\e[0m to quit.\n"

# 3. Interactive Main Loop
while true; do
    # Read user input
    read -p $'\e[1;34mUser: \e[0m' USER_INPUT
    
    # Handle break requests
    if [[ "$USER_INPUT" == "exit" || "$USER_INPUT" == "quit" ]]; then
        break
    fi
    
    # Skip empty lines
    if [[ -z "$USER_INPUT" ]]; then continue; fi

    # Update conversation history with the new user message
    HISTORY=$(echo "$HISTORY" | jq --arg msg "$USER_INPUT" '. += [{"role":"user","content":$msg}]')

    echo -ne "\e[1;32mDeepSeek: \e[0m"
    ASSISTANT_REPLY=""

    # 4. Stream and parse network data with explicit, safe regex matching
    while IFS= read -r raw_line; do
        # Strip potential Windows/network carriage returns (\r)
        line=$(echo "$raw_line" | tr -d '\r')

        # Fix: Explicit capture group matching for data payload
        if [[ "$line" =~ ^data:[[:space:]]*(.*) ]]; then
            DATA="${BASH_REMATCH[1]}"
            
            # Check for the end of the text stream
            if [[ "$DATA" == "[DONE]" ]]; then 
                break 
            fi
            
            # Fix: Added [0] array lookup selector to match streaming format
            TOKEN=$(echo "$DATA" | jq -r '.choices[0].delta.content // ""' 2>/dev/null)
            
            if [[ -n "$TOKEN" && "$TOKEN" != "null" ]]; then
                echo -n "$TOKEN"
                ASSISTANT_REPLY="${ASSISTANT_REPLY}${TOKEN}"
            fi
        fi
    done < <(curl -s -N -X POST "$API_URL" \
        -H "Content-Type: application/json" \
        -d "$(jq -n --arg model "$MODEL" --argjson msgs "$HISTORY" '{model: $model, messages: $msgs, stream: true}')")

    echo -e "\n" # Format terminal space

    # 5. Append Assistant response back into history for continuity
    HISTORY=$(echo "$HISTORY" | jq --arg reply "$ASSISTANT_REPLY" '. += [{"role":"assistant","content":$reply}]')
done
