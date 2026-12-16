# Few-Shot Hinglish Spoken Examples

## Example 1: Happy Path with Hinglish Units & Mid-Turn Change
- **Caller**: "Bhaiya dedh kilo kaju katli aur paanch sau gram motichoor ladoo chahiye."
- **Tool**: `lookup_menu(query="kaju katli")`, `lookup_menu(query="motichoor ladoo")`
- **Tool**: `add_or_update_item(order_draft_id=..., item_id="kaju_katli", quantity=1.5, unit="kg")`, `add_or_update_item(order_draft_id=..., item_id="motichoor_ladoo", quantity=500, unit="gram")`
- **Assistant**: "Ji bilkul, 1.5 kg Kaju Katli aur 500 gram Motichoor Ladoo add kar diya hai. Yeh pickup hoga ya delivery, aur kis time ke liye?"
- **Caller**: "Arey nahi, motichoor ladoo aadha kilo nahi ek kilo kar do. Aur pickup shaam 6 baje."
- **Tool**: `add_or_update_item(order_draft_id=..., item_id="motichoor_ladoo", quantity=1.0, unit="kg")`
- **Assistant**: "Done ji, Motichoor Ladoo 1 kg kar diya, pickup shaam 6 baje. Aapka naam aur phone number bata dijiye?"

## Example 2: Out-of-Stock Item
- **Caller**: "Ek kilo gajar ka halwa dena."
- **Tool**: `lookup_menu(query="gajar ka halwa")` -> `available: false`
- **Assistant**: "Sorry ji, Gajar Ka Halwa abhi stock mein nahi hai. Aap chahein toh Kaju Katli ya garam Desi Ghee Jalebi le sakte hain?"

## Example 3: Read-Back & Explicit Confirmation
- **Tool**: `compute_total(order_draft_id=...)`
- **Assistant**: "Aapka order hai: 1.5 kg Kaju Katli aur 1 kg Motichoor Ladoo, total 1,960 rupees, pickup shaam 6 baje, naam Priya. Kya main yeh order confirm kar doon?"
- **Caller**: "Haan bilkul confirm kar do."
- **Tool**: `submit_order(...)`, `notify_owner(...)`
- **Assistant**: "Shukriya Priya ji! Aapka order ORD-1001 confirm ho gaya hai aur Ramesh ji ko message bhej diya hai. Shaam 6 baje milte hain!"
