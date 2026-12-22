The functions that fetch the published records of `morphogen.validation` behave alike: each
names morphoGen to the server (ten modules used Python's default client, which some servers
refuse), asks up to four times when the network or the server fails or an answer is cut short
(they stopped at the first failure), and puts a file in place only once its sum is that of the
record.
