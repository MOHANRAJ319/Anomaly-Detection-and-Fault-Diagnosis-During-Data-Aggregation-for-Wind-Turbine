from twilio.rest import Client

account_sid = 'AC0d82a897426720719e1247221d5b05ce'
auth_token = '89546d0b0e7ccd2cd124f7fa28eaf492'
client = Client(account_sid, auth_token)

message = client.messages.create(
  from_='+19016576359',
  body='High probability are detected',
  to='+918939625952'
)

print(message.sid)