The functions that fetch the published records of `morphogen.validation` behave alike: each
names morphoGen to the server (eleven modules used Python's default client, which some servers
refuse), asks up to four times when the network or the server fails or an answer is cut short
(they stopped at the first failure), and puts a file in place only once its sum is that of the
record. `alsi_foam.fetch` downloads a whole archive, as it says, when the server answers a
range request with an error: it stopped with "File is not a zip file".
