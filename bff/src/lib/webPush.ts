// web-push 4 exposes an ESM namespace. Node 26 can require it synchronously; copy
// its named exports into one shared adapter so delivery can be replaced by local
// transports without trying to mutate the read-only namespace.
const webpush = { ...require('web-push') };
export = webpush;
