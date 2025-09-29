#!/usr/bin/env node
/**
 * Simple Hello World program in JavaScript/Node.js
 */

function main() {
    console.log("Hello, World!");
}

// Run the main function
if (require.main === module) {
    main();
}